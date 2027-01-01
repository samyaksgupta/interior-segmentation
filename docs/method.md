# Wall and floor segmentation from a single interior photo

**No pretrained or fine-tuned model is used.** The network starts from random weights and was trained by me.

## Problem formulation
Label every pixel as `other`, `wall` or `floor`. These are *semantic* classes, not colours: a white wall and a
white ceiling look alike locally, so the model needs context (where the pixel is, what surrounds it).

## Approaches compared
1. **Position prior** (no image evidence): a fixed band is wall, the bottom quarter is floor. It shows what layout alone buys.
2. **GrabCut with geometric priors** (classical): a Gaussian mixture models foreground and background colour, and a
   graph cut minimises $E(\alpha)=\sum_p -\log P(I_p\mid\alpha_p) + \gamma\sum_{p\sim q}[\alpha_p\ne\alpha_q]\,e^{-\beta\|I_p-I_q\|^2}$.
   The first term asks each pixel to match its class colour; the second makes label changes cheap only across strong edges.
   Seeds come from where floors and walls usually appear.
3. **Small U-Net trained from scratch** (539k parameters, PyTorch).

## Key design choices for the network
- **Depthwise-separable convolutions.** A 3x3 convolution costs $9\,C_{in}C_{out}HW$ multiply-adds; depthwise plus
  pointwise costs $(9C_{in}+C_{in}C_{out})HW$, roughly 8 times cheaper at these widths. This keeps CPU inference fast.
- **Encoder-decoder with skip connections.** Downsampling buys context; skips return the boundary detail it loses.
- **Dilated convolutions at 1/32 scale** enlarge the receptive field without more parameters.
- **Loss** = cross-entropy + soft Dice: $L=-\frac1N\sum_p\log \hat y_{p,c_p} + \frac12\sum_{c\in\{wall,floor\}}\left(1-\frac{2\sum_p \hat y_{pc}y_{pc}+1}{\sum_p \hat y_{pc}+\sum_p y_{pc}+1}\right)$.
  Cross-entropy gives stable per-pixel gradients; Dice optimises region overlap and is less dominated by large classes.
- **AdamW**, learning-rate warm-up then cosine decay. **Augmentation:** flip, crop/scale, brightness and colour jitter.
- **Inference:** long side 256 px, average with the mirrored image (test-time augmentation), upsample the probabilities,
  then a guided filter ($q = aI + b$ fitted in local windows) to pull mask edges towards image edges.

## Data
[ADE20K SceneParse150](https://huggingface.co/datasets/zhoubolei/scene_parse_150) (MIT CSAIL; images for
non-commercial research and education). `wall` = class 1, `floor` = class 4, unlabeled pixels are ignored. Interiors are
approximated by keeping images with at least 3% floor and 5% wall: 7,626 training images. The 2,000-image ADE validation
file, filtered the same way (756 images), is split alternately into model selection and test.
Trained on a Colab T4 GPU for 40 epochs (best validation epoch kept).

## Disclosure
External data: ADE20K. Libraries: PyTorch, NumPy, OpenCV (GrabCut, bilateral filter), Pillow, Matplotlib, PyArrow.
AI tool: Claude Code helped design and write the code and this text. No segmentation API, cloud service or external model.
