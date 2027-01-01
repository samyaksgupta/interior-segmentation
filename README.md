# Wall and floor segmentation

Upload an interior photo, get pixel masks for the **walls** and **floor**. The model was trained from random
weights (no pretrained segmentation model) and runs entirely in your browser.

**[Open the live demo](https://samyaksgupta.github.io/wall-floor-segmentation/)**

<img width="1200" height="900" alt="image" src="https://github.com/user-attachments/assets/a58ca199-cdc9-4376-a9a0-3d4195a75c68" />


## How it works

    photo -> resize to 256 px -> U-Net (539k parameters) -> average with mirrored pass -> wall / floor masks

- Depthwise-separable convolutions keep it small; skip connections keep edges.
- Loss: cross-entropy + Dice. Optimiser: AdamW with a cosine schedule.
- Trained on 7,626 interiors from ADE20K SceneParse150.

## Results on 378 held-out photos

| Method | Wall IoU | Floor IoU | Time (laptop CPU) |
|---|---|---|---|
| Position guess only | 0.37 | 0.44 | under 1 ms |
| GrabCut (classical) | 0.42 | 0.42 | 781 ms |
| U-Net | 0.64 | 0.73 | 42 ms |
| U-Net + mirrored pass | 0.65 | 0.74 | 63 ms |

Times are from PyTorch runs that also applied an edge-smoothing filter, which the web demo leaves out.

Columns below: input, ground truth, U-Net, GrabCut.

### Typical cases
<img width="1280" height="720" alt="image" src="https://github.com/user-attachments/assets/8fba761f-01b8-4b2c-9fed-1830766571e0" />


### Failure cases
<img width="1280" height="720" alt="image" src="https://github.com/user-attachments/assets/762dcde5-47b0-4057-8b93-35294cade58f" />


Unusual viewpoints, large foreground furniture, look-alike planes and open doorways cause most errors.
Rugs are a separate class in the training data, so they are often left out of the floor.

## Files

| File | Purpose |
|---|---|
| `index.html` | page and write-up |
| `app.js` | preprocessing, inference and drawing |
| `model.onnx` | trained weights |

## Credits

Data: [ADE20K](https://groups.csail.mit.edu/vision/datasets/ADE20K/) (MIT CSAIL), for non-commercial research and
education. Tools: PyTorch, ONNX Runtime Web, OpenCV. Built with help from Claude Code.
