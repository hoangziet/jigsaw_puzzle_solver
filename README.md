# Jigsaw Puzzle Solver

This project reconstructs shuffled image puzzles using deep features extracted from a pretrained CNN (ResNet18) and a beam search algorithm.

---

## Example

Ground truth:
```
gt = [7, 10, 3, 12, 6,
      1, 11, 5, 4, 9,
      14, 0, 8, 13, 2]
```

Visualization:
![Sample](./assets/image/sample_image_22.png)

---

## Project Structure

```
configs.py     # Global constants and parameters
utils.py       # Helper functions: image slicing, visualization, GT loading
main.py        # Core solver: feature extraction + beam search reconstruction
```

---

## How to Run

1. Install dependencies:
```
pip install -r requirements.txt
```

2. Run solver  
   ```
   python main.py
   ```

3. Results  
   - Predicted layouts saved to `./predictions.csv`
   - Debug images in `./debug/`
   - PPA score (Piece Placement Accuracy) saved as `.txt` per image

---

## How It Works

1. Each puzzle piece is extracted and edges are compared using ResNet18 features.  
2. Cosine similarity is used as a distance metric.  
3. Beam search explores possible arrangements and minimizes total edge distance.  
4. The final reconstructed image is saved for inspection.

---

---

## Output Example

After running:
```
Debug image saved at: ./debug/image_022_shuffled.png
PPA: 1.000
```
