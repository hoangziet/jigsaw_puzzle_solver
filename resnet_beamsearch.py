import heapq
import os

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm

import configs
from utils import (display_image, extract_edges, extract_pieces, get_debug,
                   get_gt_indexes)

# === Model & transforms ===
model = models.resnet18(weights="DEFAULT")
model = nn.Sequential(*list(model.children())[:-1])
model.eval().to(configs.DEVICE)

transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
cosine_similarity = nn.CosineSimilarity(dim=0)


def get_feature(image_array):
    img = Image.fromarray(image_array)
    img_t = transform(img).unsqueeze(0).to(configs.DEVICE)
    with torch.no_grad():
        feature = model(img_t).squeeze()
    return feature


def extract_edge_feature(edge):
    return {k: get_feature(v) for k, v in edge.items()}


def cosine_distance(feat1, feat2):
    return 1 - cosine_similarity(feat1, feat2)


def build_cost_matrix(pieces, use_edges=True):
    n = configs.NUM_PIECES
    if use_edges:
        edges = [extract_edges(piece) for piece in pieces]
        features = [extract_edge_feature(edge) for edge in edges]
        cost_h = np.full((n, n), np.inf)
        cost_v = np.full((n, n), np.inf)

        for i in range(n):
            for j in range(n):
                if i != j:
                    cost_h[i, j] = cosine_distance(features[i]["right"], features[j]["left"]).item()
                    cost_v[i, j] = cosine_distance(features[i]["bottom"], features[j]["top"]).item()
        return cost_h, cost_v


def evaluate_arrangement(grid, cost_h, cost_v):
    total = 0.0
    for r in range(configs.NROWS):
        for c in range(configs.NCOLS - 1):
            total += cost_h[grid[r, c], grid[r, c + 1]]
    for r in range(configs.NROWS - 1):
        for c in range(configs.NCOLS):
            total += cost_v[grid[r, c], grid[r + 1, c]]
    return total


def beam_search(pieces, cost_h, cost_v, beam_width=5, fixed_topleft=None):
    n = configs.NUM_PIECES
    grid = [None] * n
    used = set()

    if fixed_topleft is not None:
        grid[0] = fixed_topleft
        used.add(fixed_topleft)

    queue = []
    heapq.heappush(queue, (0, 1 if fixed_topleft is not None else 0, grid[:], used.copy()))

    best_cost = float("inf")
    best_grid = None
    visited = set()

    while queue:
        cur_cost, pos, grid, used = heapq.heappop(queue)
        if pos == n:
            if cur_cost < best_cost:
                best_cost = cur_cost
                best_grid = grid
            continue

        state_hash = (tuple(sorted(used)), pos)
        if state_hash in visited:
            continue
        visited.add(state_hash)

        row, col = divmod(pos, configs.NCOLS)
        candidates = []
        for i in range(n):
            if i in used:
                continue
            add_cost = 0.0
            if col > 0:
                add_cost += cost_h[grid[pos - 1], i]
            if row > 0:
                add_cost += cost_v[grid[pos - configs.NCOLS], i]
            candidates.append((add_cost, i))

        candidates.sort(key=lambda x: x[0])
        for add_cost, i in candidates[:beam_width]:
            if np.isinf(add_cost):
                continue
            new_grid = grid[:]
            new_grid[pos] = i
            new_used = used.copy()
            new_used.add(i)
            heapq.heappush(queue, (cur_cost + add_cost, pos + 1, new_grid, new_used))

    return best_grid


def solve(pieces, fixed_topleft=None, beam_width=5, use_edges=True):
    cost_h, cost_v = build_cost_matrix(pieces, use_edges)
    if fixed_topleft is not None:
        return beam_search(pieces, cost_h, cost_v, beam_width, fixed_topleft)

    best_cost = float("inf")
    best_grid = None
    for start in range(configs.NUM_PIECES):
        grid = beam_search(pieces, cost_h, cost_v, beam_width, start)
        if grid is not None:
            cost = evaluate_arrangement(
                np.array(grid).reshape(configs.NROWS, configs.NCOLS),
                cost_h, cost_v
            )
            if cost < best_cost:
                best_cost = cost
                best_grid = grid
    return best_grid


def ppa_score(gt, best_grid):
    gt = np.array(gt)
    pred = np.array(best_grid)
    true = np.sum(gt == pred)
    return true / len(gt)


def run(image_filename, topleft=None, debug=True):
    image_path = os.path.join(configs.IMAGE_DIR, image_filename)
    image = cv2.imread(image_path)
    pieces = extract_pieces(image)

    best_grid = solve(pieces, fixed_topleft=topleft)

    if debug:
        get_debug(pieces, best_grid, image_filename)
    return best_grid


def run_all(eval=True):
    image_filenames = os.listdir(configs.IMAGE_DIR)
    result = []

    for image_filename in tqdm(image_filenames, desc="Solving puzzle", ncols=100):
        gt, fixed_topleft = get_gt_indexes(image_filename)
        best_grid = run(image_filename, topleft=None, debug=True)
        grid_2d = np.array(best_grid).reshape(configs.NROWS, configs.NCOLS)

        row = {"image_filename": image_filename}
        for r in range(configs.NROWS):
            for c in range(configs.NCOLS):
                row[f"piece_at_{r}_{c}"] = int(grid_2d[r, c])
        result.append(row)

        if eval:
            score = ppa_score(gt, best_grid)
            txt_path = os.path.join(configs.DEBUG_DIR, image_filename.replace(".png", ".txt"))
            with open(txt_path, "w") as f:
                f.write(f"PPA: {score:.4f}")

    df = pd.DataFrame(result)
    df.to_csv(configs.OUTPUT_PATH, index=False)


if __name__ == "__main__":
    run_all()