# Diabetic Retinopathy Detection and Classification Using Deep Learning

Five-class grading of retinal fundus images (0 No DR ... 4 Proliferative DR) with TensorFlow/Keras.

> Research/educational tool only. NOT a medical device; it does not replace an ophthalmologist.

## Structure
```
dr_project/
├── config.py            settings
├── prepare_data.py      step 1: validate, preprocess, split
├── train.py             step 2: two-phase training
├── evaluate.py          step 3: metrics and figures
├── predict.py           step 4: single image
├── requirements.txt
├── src/                 preprocessing, data, model, metrics, plots, utils
├── tools/make_smoke_data.py   fake images to test the code only
├── dataset/   models/   outputs/
```

## 1. Install (Python 3.12 recommended; tested with 3.12.3 + TensorFlow 2.22.0, CPU)
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Training on a GPU is strongly recommended. TensorFlow has no GPU support on native Windows:
use WSL2 (Linux), then `pip install "tensorflow[and-cuda]==2.22.0"`, or use Google Colab / Kaggle Notebooks.
The first run downloads ImageNet weights (internet required).

## 2. Check the installation (optional, no medical meaning)
```bash
python tools/make_smoke_data.py
python prepare_data.py --images-dir dataset/smoke/images --labels-csv dataset/smoke/labels.csv --img-size 96
python train.py --no-pretrained --head-epochs 1 --finetune-epochs 1 --batch-size 8
python evaluate.py
python predict.py dataset/smoke/images/fake_004.png
```
Then delete `models/best_model.keras`, `models/run_config.json` and the contents of `outputs/`.
Never report these numbers.

## 3. Add the dataset
**APTOS 2019** (recommended): join the Kaggle competition `aptos2019-blindness-detection`,
accept its rules, download `train.csv` and `train_images.zip`, then arrange:
```
dataset/train.csv            columns: id_code, diagnosis
dataset/train_images/*.png
```
The Kaggle test images have no public labels, so this project creates its own test split from the training data.

**EyePACS** (larger): Kaggle `diabetic-retinopathy-detection`, CSV columns `image, level`:
```bash
python prepare_data.py --images-dir /path/to/images --labels-csv /path/to/trainLabels.csv
```

## 4. Train
```bash
python prepare_data.py                  # EfficientNetB3, 300x300
python train.py                         # out of memory? add --batch-size 8
```
Lighter option: `python prepare_data.py --arch efficientnetb0` then `python train.py --arch efficientnetb0`.
Outputs: `models/best_model.keras` (highest validation QWK), `models/run_config.json`,
`outputs/training_log.csv`, `outputs/training_curves.png`, `outputs/splits/`.

### Comparing models (use validation, never test)
Each run overwrites the previous one. After each run:
```bash
python evaluate.py --split val
```
then copy `models/best_model.keras` + `models/run_config.json` into e.g. `models/efficientnetb3/`,
and copy the `outputs/` results you want to keep. All compared models must use the same split
(same data and seed). Use the same `--img-size` for a strictly controlled comparison.

## 5. Test (once, after choosing the final model)
```bash
python evaluate.py --split test
# or: python evaluate.py --model models/efficientnetb3/best_model.keras
```
Results are written to `outputs/evaluation_test/`.

## 6. Predict a new image
```bash
python predict.py path/to/fundus.jpg
```
The model always returns one of the five grades, even for a photo that is not a retina.
Softmax confidence is not a calibrated probability of being correct.
