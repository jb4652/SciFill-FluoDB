"""Train and compare FluoDB-Lite completion policies on held-out measurements."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
import torch
from torch import nn
from torch.nn import functional as F


TARGETS = ["absorption/nm", "emission/nm", "plqy", "e/m-1cm-1"]
KEYS = ["smiles", "solvent"]


def chemistry(df):
    """Descriptor computation is row-local and uses no measurement labels."""
    RDLogger.DisableLog("rdApp.error")
    fingerprint = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)
    features = []
    indices = []
    groups = []
    for column in KEYS:
        ids, strings = pd.factorize(df[column], sort=True)
        rows = []
        for smiles in strings:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                rows.append(np.zeros(520, dtype=np.float32))
                scaffold = ""
            else:
                rows.append(np.r_[fingerprint.GetFingerprintAsNumPy(mol), [
                    Descriptors.MolWt(mol) / 500,
                    Crippen.MolLogP(mol) / 5,
                    rdMolDescriptors.CalcTPSA(mol) / 100,
                    rdMolDescriptors.CalcNumHBD(mol) / 5,
                    rdMolDescriptors.CalcNumHBA(mol) / 10,
                    rdMolDescriptors.CalcNumRotatableBonds(mol) / 10,
                    rdMolDescriptors.CalcNumAromaticRings(mol) / 5,
                    1,
                ]])
                scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if column == "smiles" else ""
            if column == "smiles":
                groups.append(scaffold or f"molecule:{smiles}")
        features.append(torch.tensor(np.array(rows), dtype=torch.float32))
        indices.append(torch.tensor(ids))
    return features, torch.stack(indices, dim=1), np.asarray(groups)[indices[0].numpy()]


def split_rows(df, groups, split, seed):
    if split == "official":
        return tuple(torch.tensor(np.flatnonzero(df["split"].eq(part))) for part in ("train", "valid", "test"))

    rng = np.random.default_rng(seed)
    labels, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    order = rng.permutation(len(labels))
    buckets = np.empty(len(labels), dtype=int)
    # Allocate large groups first to approach the requested row proportions.
    order = order[np.argsort(-counts[order], kind="stable")]
    remaining = np.array([0.7, 0.1, 0.2]) * len(df)
    for group in order:
        part = np.argmax(remaining / [0.7, 0.1, 0.2])
        buckets[group] = part
        remaining[part] -= counts[group]
    return tuple(torch.tensor(np.flatnonzero(buckets[inverse] == part)) for part in range(3))


def mlp(input_size, hidden, output_size):
    return nn.Sequential(nn.Linear(input_size, hidden), nn.LayerNorm(hidden),
                         nn.SiLU(), nn.Linear(hidden, output_size))


class HeteroImputer(nn.Module):
    """Measurement-to-entity and entity-to-measurement messages by relation."""

    def __init__(self, features, hidden=64):
        super().__init__()
        self.encoders = nn.ModuleList(mlp(x.shape[1], hidden, hidden) for x in features)
        self.measurement = mlp(2 * hidden + 8, hidden, hidden)
        self.to_entity = nn.ModuleList(nn.Linear(hidden, hidden) for _ in features)
        self.entity_update = nn.ModuleList(mlp(2 * hidden + 1, hidden, hidden) for _ in features)
        self.to_measurement = nn.ModuleList(nn.Linear(hidden, hidden) for _ in features)
        self.decode = mlp(3 * hidden, hidden, 4)

    def forward(self, features, context_ids, context_values, visible, query=None):
        entities = [encoder(x) for encoder, x in zip(self.encoders, features)]

        def encode(ids, values, mask):
            return self.measurement(torch.cat([
                entities[0][ids[:, 0]], entities[1][ids[:, 1]],
                torch.where(mask, values, 0), mask.float(),
            ], dim=1))

        measurements = encode(context_ids, context_values, visible)
        states = []
        for relation, entity in enumerate(entities):
            index = context_ids[:, relation]
            messages = self.to_entity[relation](measurements)
            total = torch.zeros_like(entity).index_add_(0, index, messages)
            degree = torch.bincount(index, minlength=len(entity)).float().unsqueeze(1)
            update = self.entity_update[relation](torch.cat([
                entity, total / degree.clamp_min(1), degree.log1p(),
            ], dim=1))
            states.append(entity + update)
        if query is None:
            query_ids, query_state = context_ids, measurements
        else:
            query_ids, values, mask = query
            query_state = encode(query_ids, values, mask)
        return self.decode(torch.cat([
            query_state,
            self.to_measurement[0](states[0][query_ids[:, 0]]),
            self.to_measurement[1](states[1][query_ids[:, 1]]),
        ], dim=1))


def hide_observations(observed, generator):
    random_mask = torch.rand(observed.shape, generator=generator) < 0.25
    row_policy = torch.rand((len(observed), 1), generator=generator)
    # Also mimic the two dominant source-specific blocks without using source as a feature.
    return observed & torch.where(row_policy < 0.15, torch.tensor([1, 1, 1, 0], dtype=torch.bool),
                                  torch.where(row_policy < 0.30, torch.tensor([0, 0, 0, 1], dtype=torch.bool),
                                              random_mask))


def weighted_loss(prediction, target, weight, robust=False):
    residual = prediction - torch.nan_to_num(target)
    error = F.smooth_l1_loss(residual, torch.zeros_like(residual), reduction="none") if robust else residual.square()
    return ((error * weight).sum(0) / weight.sum(0).clamp_min(1)).mean()


def train_imputer(features, ids, values, train, valid, epochs, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = HeteroImputer(features)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    train_obs, valid_obs = values[train].isfinite(), values[valid].isfinite()
    valid_hidden = hide_observations(valid_obs, torch.Generator().manual_seed(909))
    best = float("inf")
    for _ in range(epochs):
        hidden = hide_observations(train_obs, rng)
        prediction = model(features, ids[train], values[train], train_obs & ~hidden)
        loss = weighted_loss(prediction, values[train], hidden, robust=True)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            prediction = model(features, ids[train], values[train], train_obs,
                               (ids[valid], values[valid], valid_obs & ~valid_hidden))
            score = weighted_loss(prediction, values[valid], valid_hidden, robust=True).item()
        if score < best:
            best, state = score, deepcopy(model.state_dict())
    model.load_state_dict(state)
    with torch.no_grad():
        pseudo = model(features, ids[train], values[train], train_obs)
    return model, pseudo


def train_predictor(features, ids, values, train, valid, valid_mask, test, pseudo, weight, epochs, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    x = torch.cat([features[0][ids[:, 0]], features[1][ids[:, 1]]], dim=1)
    model = nn.Sequential(mlp(x.shape[1], 192, 128), nn.SiLU(), nn.Dropout(0.1), nn.Linear(128, 4))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    targets = values[train].clone()
    observed = targets.isfinite()
    weights = observed.float()
    if pseudo is not None:
        targets = torch.where(observed, targets, pseudo)
        weights[~observed] = weight
    best = float("inf")
    for _ in range(epochs):
        model.train()
        for batch in torch.randperm(len(train), generator=rng).split(512):
            loss = weighted_loss(model(x[train[batch]]), targets[batch], weights[batch], robust=True)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            score = weighted_loss(model(x[valid]), values[valid], valid_mask, robust=True).item()
        if score < best:
            best, state = score, deepcopy(model.state_dict())
    model.load_state_dict(state)
    with torch.no_grad():
        return model(x[test])


def evaluation_mask(raw):
    mask = raw.isfinite()
    mask[:, 2] &= raw[:, 2] > 0
    mask[:, 3] &= raw[:, 3] >= 100
    return mask


def physical_units(prediction, mean, scale):
    result = (prediction * scale + mean).numpy().astype(np.float64)
    result[:, :2] = result[:, :2].clip(min=1)
    result[:, 2] = result[:, 2].clip(0, 1)
    return result


def metrics(y, pred):
    errors = pred - y
    mse = np.mean(errors ** 2)
    return dict(n=len(y), mae=float(np.abs(errors).mean()), mse=float(mse),
                rmse=float(np.sqrt(mse)), r2=float(1 - mse / np.var(y)))


def paired_interval(y, baseline, candidate, group):
    """Resample molecule or scaffold clusters on paired seed-averaged errors."""
    delta = (np.abs(candidate - y) - np.abs(baseline - y)).mean(0)
    _, index = np.unique(group, return_inverse=True)
    sums, counts = np.bincount(index, weights=delta), np.bincount(index)
    rng = np.random.default_rng(2025)
    samples = rng.integers(len(sums), size=(1000, len(sums)))
    return dict(delta_mae=float(delta.mean()),
                ci95=np.quantile(sums[samples].sum(1) / counts[samples].sum(1), [0.025, 0.975]).tolist())


def export_completion(df, generated, destination):
    completed = df.copy()
    generated = generated.copy()
    generated[:, 3] = np.power(10.0, generated[:, 3])
    for j, target in enumerate(TARGETS):
        completed[f"imputed_{target}"] = completed[target].isna()
        completed[target] = completed[target].fillna(pd.Series(generated[:, j], index=completed.index))
    completed.to_csv(destination, index=False)


def prepare_targets(df, train):
    raw = torch.tensor(df[TARGETS].to_numpy(), dtype=torch.float32)
    transformed = raw.clone()
    transformed[:, 3] = raw[:, 3].log10()
    mean = torch.nanmean(transformed[train], dim=0)
    scale = torch.nanmean((transformed[train] - mean).square(), dim=0).sqrt()
    return raw, transformed, mean, scale


def export_full_completion(df, graph, features, ids, normalized, train, mean, scale,
                           generated_train, destination):
    with torch.no_grad():
        observed = normalized.isfinite()
        completed = graph(features, ids[train], normalized[train], observed[train],
                          (ids, normalized, observed))
    generated = physical_units(completed, mean, scale)
    generated[train.numpy()] = generated_train
    export_completion(df, generated, destination)


def run(df, features, ids, scaffolds, args, split):
    train, valid, test = split_rows(df, scaffolds, split, args.split_seed)
    assert set(train.tolist()).isdisjoint(test.tolist())
    if split == "scaffold":
        assert not set(scaffolds[train]) & set(scaffolds[test])
        assert not set(scaffolds[valid]) & (set(scaffolds[train]) | set(scaffolds[test]))
    raw, transformed, mean, scale = prepare_targets(df, train)
    normalized = (transformed - mean) / scale
    valid_mask, test_mask = evaluation_mask(raw[valid]), evaluation_mask(raw[test]).numpy()
    y = transformed[test].numpy()
    medians = torch.nanmedian(normalized[train], dim=0).values.expand(len(train), -1)
    results = dict(rows=dict(train=len(train), valid=len(valid), test=len(test)), seeds={}, paired={})
    predictions = {"observed": [], "median": [], "hetero": []}
    # Fixed holdout masks across seeds, evaluated only after checkpoint selection.
    test_observed = normalized[test].isfinite()
    test_hidden = hide_observations(test_observed, torch.Generator().manual_seed(901))
    for seed in args.seeds:
        graph, pseudo = train_imputer(features, ids, normalized, train, valid, args.graph_epochs, seed)
        with torch.no_grad():
            mask = normalized[train].isfinite()
            masked = graph(features, ids[train], normalized[train], mask,
                           (ids[test], normalized[test], test_observed & ~test_hidden))
        masked_values = physical_units(masked, mean, scale)
        imputation = {}
        for j, target in enumerate(TARGETS):
            use = test_hidden[:, j].numpy()
            imputation[target] = {
                "median": metrics(y[use, j], physical_units(medians[:1], mean, scale)[0, j]
                                  + np.zeros(use.sum())),
                "hetero": metrics(y[use, j], masked_values[use, j]),
            }
        results["seeds"][seed] = dict(imputation=imputation, downstream={})
        # Project pseudo-labels to the same physical bounds used for predictions.
        pseudo = (torch.tensor(physical_units(pseudo, mean, scale), dtype=torch.float32) - mean) / scale
        for method, extra in [("observed", None), ("median", medians), ("hetero", pseudo)]:
            pred = train_predictor(features, ids, normalized, train, valid, valid_mask, test,
                                   extra, args.pseudo_weight, args.predictor_epochs, seed)
            pred = physical_units(pred, mean, scale)
            predictions[method].append(pred)
            results["seeds"][seed]["downstream"][method] = {
                target: metrics(y[test_mask[:, j], j], pred[test_mask[:, j], j])
                for j, target in enumerate(TARGETS)
            }
        if seed == args.seeds[0]:
            generated_train = physical_units(pseudo, mean, scale)
            export_completion(df.iloc[train.numpy()], generated_train,
                              args.output / f"{split}-completed-train.csv")
            if split == "official":
                export_full_completion(df, graph, features, ids, normalized, train, mean, scale,
                                       generated_train, args.output / "official-completed-full.csv")
        print(f"{split} seed {seed} complete", flush=True)
    groups = df.iloc[test.numpy()].smiles.to_numpy() if split == "official" else scaffolds[test]
    for method in ("median", "hetero"):
        results["paired"][method] = {}
        for j, target in enumerate(TARGETS):
            use = test_mask[:, j]
            results["paired"][method][target] = paired_interval(
                y[use, j], np.stack(predictions["observed"])[:, use, j],
                np.stack(predictions[method])[:, use, j], groups[use],
            )
    rows = df.iloc[test.numpy()][KEYS].copy()
    for j, target in enumerate(TARGETS):
        rows[f"true_{target}"] = y[:, j]
        rows[f"scored_{target}"] = test_mask[:, j]
        for method, values in predictions.items():
            for seed, pred in zip(args.seeds, values):
                rows[f"{method}_{seed}_{target}"] = pred[:, j]
    rows.to_csv(args.output / f"{split}-test-predictions.csv", index=False)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Path to FluoDB-Lite.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=("official", "scaffold"), default=["official", "scaffold"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--split-seed", type=int, default=2025)
    parser.add_argument("--graph-epochs", type=int, default=65)
    parser.add_argument("--predictor-epochs", type=int, default=45)
    parser.add_argument("--pseudo-weight", type=float, default=0.25)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.graph_epochs, args.predictor_epochs, args.threads) < 1 or not 0 < args.pseudo_weight <= 1:
        parser.error("epochs and threads must be positive, and pseudo-weight must be in (0, 1]")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be unique")
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.data)
    if df.duplicated(KEYS).any() or df[KEYS].isna().any().any():
        raise ValueError("FluoDB-Lite must have unique nonmissing molecule–solvent keys")
    if set(df["split"]) != {"train", "valid", "test"}:
        raise ValueError("FluoDB-Lite must contain the official train/valid/test partition")
    features, ids, scaffolds = chemistry(df)
    results = {"settings": {key: str(value) if isinstance(value, Path) else value
                            for key, value in vars(args).items()}, "experiments": {}}
    for split in args.splits:
        results["experiments"][split] = run(df, features, ids, scaffolds, args, split)
        (args.output / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
