# EndoWLI-NBI Mobil Analiz

[EndoWLI.apk](../EndoWLI.apk) proje kökünde yer alan imzalı debug APK’dır. Boyutu **233,38 MB** (233.379.685 bayt). Android 8.0 ve üzerini, `arm64-v8a`, `armeabi-v7a` ve `x86_64` mimarilerini destekler. Varsayılan **ResNet34** ile birlikte **ResNet18** ve **ResNet50** ağırlıkları APK’ya gömülüdür.

## Telefona kurulum

1. `derin-ogrenme\EndoWLI.apk` dosyasını USB ile telefona kopyalayın ve **Dosyalar** uygulamasından açın.
2. Android isterse APK’yı açan uygulama için **Bu kaynaktan izin ver** seçeneğini etkinleştirin ve **Yükle**’ye dokunun.
3. **EndoWLI-NBI Mobil Analiz** uygulamasında **Galeriden seç** ile cihazdaki bir görüntüyü açın, ardından **Analiz et**’e dokunun. Modeli üstteki menüden değiştirebilirsiniz. **Grad-CAM göster** en yüksek skoru alan sınıfın ısı haritasını açar.

Çıkarım cihazda çalışır. Uygulamanın internet izni yoktur ve görüntüler sunucuya gönderilmez.

> Araştırma amaçlı model çıktısıdır. Klinik tanı aracı değildir.

## Doğrulama

Her model, verilen `best.pt` dosyasının `state_dict` ağırlıklarıyla masaüstündeki `pipeline.load_model` üzerinden yüklendi ve FP32 ONNX olarak dışa aktarıldı. Checkpoint’teki sınıf sırası **EGC, HGIN, IM&CG, LGIN** şeklindedir. Android, EXIF yönünü uyguladıktan sonra RGB görüntüyü Pillow 13 ile uyumlu bicubic örnekleme ve ortalanmış siyah letterbox ile 224 × 224 boyutuna getirir. Girdi FP32 `[1, 3, 224, 224]` biçimindedir. Checkpoint’teki mean değeri `[0.485, 0.456, 0.406]`, std değeri `[0.229, 0.224, 0.225]` şeklindedir. Uygulama dört logite bir kez softmax uygular. [ONNX Runtime Java API](https://onnxruntime.ai/docs/get-started/with-java.html), [Pillow 13 yeniden örnekleme kodu](https://github.com/python-pillow/Pillow/blob/13.0.0/src/libImaging/Resample.c)

| Model | Python ve ONNX aynı sınıf | En büyük ONNX skor farkı | Python ve Android aynı sınıf | En büyük Android skor farkı |
| --- | ---: | ---: | ---: | ---: |
| ResNet34 | 360/360 | 2,79 × 10⁻⁵ | 20/20 | 8,43 × 10⁻⁸ |
| ResNet18 | 360/360 | 3,10 × 10⁻⁶ | 20/20 | 1,26 × 10⁻⁶ |
| ResNet50 | 360/360 | 1,58 × 10⁻⁵ | 20/20 | 7,67 × 10⁻⁶ |

Farklar 0–1 ölçeğinde, dört sınıf içindeki en büyük mutlak softmax farkıdır. Masaüstü testi `Dataset_resnet/test` bölümünün tamamını kapsar. Android 16 x86_64 emülatöründe model başına her sınıftan üç JPEG ve sekiz EXIF yön örneği çalıştırıldı. Bu 20 girdinin tamamında letterbox sonrası RGB değerleri Python referansıyla piksel düzeyinde eşleşti. Son APK’da uçak modu açık ve Wi-Fi kapalıyken galeriden seçim, üç modelin sonuç ekranları ve Grad-CAM penceresi doğrulandı. Cihaz doğrulaması emülatörle sınırlıdır.

Grad-CAM, global ortalama havuzlama ve doğrusal sınıflandırıcı başlığının sınıf logitine göre gradyanını kullanır. Normalize edilmiş ONNX ısı haritaları, masaüstündeki PyTorch autograd çıktısıyla karşılaştırıldı. Üç modeldeki en büyük fark 1,33 × 10⁻⁵ oldu.

[ResNet34 görüntü bazında CSV](dogrulama/resnet34_python_onnx.csv) · [ResNet18 CSV](dogrulama/resnet18_python_onnx.csv) · [ResNet50 CSV](dogrulama/resnet50_python_onnx.csv) · [Android görüntü bazında skorlar ve farklar](dogrulama/android_parity.json)

## Yeniden derleme

JDK 17, Android SDK Platform 35 ve Build Tools 34.0.0 ile bu klasörde `.\gradlew.bat :app:assembleDebug` çalıştırın. APK, `app/build/outputs/apk/debug/app-debug.apk` konumuna yazılır. ONNX dosyaları projede hazırdır. Dönüşümü tekrarlamak için proje kökünde aşağıdaki komutları çalıştırabilirsiniz. Ayrı ortam dönüştürme bağımlılıklarını içerir ve mevcut PyTorch ile timm paketlerini yerinden okur.

```powershell
.\.venv\Scripts\python.exe -m venv --system-site-packages .\Android_EndoWLI\.venv-export
.\Android_EndoWLI\.venv-export\Scripts\python.exe -m pip install onnx==1.19.1 onnxruntime==1.23.2
$env:PYTHONPATH = (Resolve-Path -LiteralPath '.venv/Lib/site-packages').Path
.\Android_EndoWLI\.venv-export\Scripts\python.exe -B .\Android_EndoWLI\tools\export_validate.py resnet34 resnet18 resnet50
```

APK SHA-256 `0c2e1895a5811a66b8c92fe937252b1dc88ee56478cff7451de225842c0f7ea2`
