# EndoWLI Android — on-device inference

A Kotlin Android application implementing gastric lesion classification and Grad-CAM using ONNX Runtime. The default model is ResNet34; ResNet18 and ResNet50 are also supported. No internet permission is requested.

## Requirements

- Android 8.0 (API 26) or newer
- JDK 17; Android SDK Platform 35 and Build Tools 34.0.0 (original build setup)
- Windows PowerShell / Android Studio, Gradle wrapper included
- Original exported ONNX weights, restored from the private backup, or trained PyTorch checkpoints for export

**The APK, ONNX binaries, clinical images and parity fixtures are not included in this repository.** Source and model metadata are included. Building the source alone does not yield working trained inference without the corresponding model files.

## Restore or export models

Place the restored ONNX models here:

```text
app/src/main/assets/models/resnet18.onnx
app/src/main/assets/models/resnet34.onnx
app/src/main/assets/models/resnet50.onnx
```

The matching JSON metadata files are already in the source tree. Alternatively, restore the three original `best.pt` files under `output_resnet/train/<run-name>/` and the original test dataset under `Dataset_resnet/test/` at the repository root. The export script uses these specific run names.

After installing the [Python environment](../README.md#quick-start), run from the repository root:

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install onnx==1.19.1 onnxruntime==1.23.2
& $python .\Android_EndoWLI\tools\export_validate.py resnet34 resnet18 resnet50
```

This regenerates ONNX models, metadata and private validation fixtures/reports. Preserve the original private backup and do not commit the generated medical-image fixtures.

## Build and run

Configure the SDK in Android Studio or the local SDK configuration (not committed). From the repository root:

```powershell
cd Android_EndoWLI
.\gradlew.bat :app:assembleDebug
```

The debug APK is produced at `app/build/outputs/apk/debug/app-debug.apk`. Install on an authorized test device. The original privately archived debug APK is also available to the project owner.

1. Choose an endoscopy image from the gallery.
2. Select the model and run analysis.
3. Inspect the predicted class and scores; open the Grad-CAM heatmap.

## Inference and historical verification

The exported model receives FP32 RGB input of shape `[1,3,224,224]`, after EXIF orientation, bicubic letterbox and ImageNet normalization. The fixed class order is EGC, HGIN, IM&CG, LGIN. Softmax is applied once to the four logits. The exported feature maps support class-specific Grad-CAM.

The original development README documented these parity tests (not repeated during the repository documentation update):

| Model | Python vs ONNX matching classes | Max score difference | Python vs Android matching classes | Max score difference |
| --- | ---: | ---: | ---: | ---: |
| ResNet18 | 360/360 | 3.10e-6 | 20/20 | 1.26e-6 |
| ResNet34 | 360/360 | 2.79e-5 | 20/20 | 8.43e-8 |
| ResNet50 | 360/360 | 1.58e-5 | 20/20 | 7.67e-6 |

The desktop comparison used the complete test image split; Android tests ran on an Android 16 x86_64 emulator, including EXIF orientation samples. The original notes also report offline gallery, prediction and Grad-CAM checks. Private image fixtures and per-image reports are excluded, so these checks cannot be independently reproduced without the authorized archive. Results do not establish compatibility with every physical device.

**Educational research only — not a clinical diagnosis tool.**
