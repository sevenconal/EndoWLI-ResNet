# EndoWLI-NBI v2 — kontrollü yeni deney

Windows proje kökünde ZIP'i açın; `EndoWLI_v2` klasörü oluşmalı. Eski Dataset ve output klasörlerini silmeyin. Mevcut `.venv` kullanılacak. Aşağıdaki komutlar PowerShell içindir.

## 1. Veri hazırlama ve kısa pilot (test görüntülerini modele vermeden)

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python .\EndoWLI_v2\split.py --source ".\EndoWLI-NBI Dataset\EndoWLI-NBI" --patient-csv ".\EndoWLI-NBI Dataset\EndoWLI-NBI\patients.csv" --prior-manifest ".\Dataset\split_manifest.csv" --output .\Dataset_v2 --per-class 0 --seed 42
if ($LASTEXITCODE -eq 0) {
    & $python .\EndoWLI_v2\train_all.py --data .\Dataset_v2 --output .\output_v2_pilot --models efficientnet_b0 efficientnet_b3 efficientnet_b5 --epochs 200 --patience 45 --batch-size 2 --accum-steps 8 --image-size 224 --optimizer adamw --lr 0.0001 --weight-decay 0.001 --transfer-learning --augmentation --no-amp --freeze-bn --class-weighted --grad-clip 1 --fine-tune-last-stages 2 --dropout 0.3 --pilot-epochs 2 --max-train-batches 64 --best-by val_macro_f1 --device cuda --seed 42
}
```

Pilot yalnızca 2 epoch/model ve her epoch 64 eğitim batch'i (128 görüntü), tüm validation seti; nihai eğitim değildir. Pilot ayrı klasörde saklanır. İlk hatada durur. Dataset_v2 zaten varsa split.py üzerine yazmaz; mevcut split_summary.json kontrol edilmeden tekrar kullanılmamalı.

## 2. Tam eğitim (pilot sonuçları incelendikten sonra)

```powershell
& $python .\EndoWLI_v2\train_all.py --data .\Dataset_v2 --output .\output_v2 --models efficientnet_b0 efficientnet_b3 efficientnet_b5 --epochs 200 --patience 45 --batch-size 2 --accum-steps 8 --image-size 224 --optimizer adamw --lr 0.0001 --weight-decay 0.001 --transfer-learning --augmentation --no-amp --freeze-bn --class-weighted --grad-clip 1 --fine-tune-last-stages 2 --dropout 0.3 --best-by val_macro_f1 --device cuda --seed 42
```

Tüm uygun görüntüler kullanılır. Hasta ve piksel kopyası kontrolü korunur. Önceki manifestte bölümü bilinen hastalar (ve kopya ile bağlı hasta grupları) aynı bölümde kalır. Yeni atanacak gruplar %70/%15/%15 görüntü hedeflerine yaklaştırılır; grup kısıtları nedeniyle tam oranlar garanti değildir. Eğitimde sınıf ağırlıkları N/(4*n_c) kullanılır, gerçek validation/test dağılımı yapay olarak eşitlenmez. Raporlanan train/val loss ağırlıksız cross-entropy'dir; optimizer ağırlıklı loss kullanır. FP32, BatchNorm running statistics sabit, gradient clipping, dropout ve son iki EfficientNet stage + head fine-tuning kullanılır; ilk stage'ler dondurulur. Üç model aynı ayarlara sahiptir. Pilotta ve tam eğitimde scheduler 200 epoch hedefiyle kurulur. Checkpoint en yüksek validation macro-F1'e göre seçilir. Pilot checkpoint'leri nihai değerlendirmede kullanılmaz.

Eski test sonuçları daha önce görüldüğü için bu yeni deneyin test seti tamamen bağımsız, daha önce hiç görülmemiş bir dış doğrulama değildir. Eski test hastaları eğitim setine taşınmaz. Gerçek sınıf/hasta sayıları split_summary.json'dan alınır.

Kontroller: Python derleme, sentetik hasta bölme/önceki hasta koruma, CPU üzerinde oyuncak ağ ile ağırlıklı eğitim, BatchNorm sabitleme ve NaN yakalama kontrolü. Gerçek timm EfficientNet/CUDA ve gerçek veri ile burada uçtan uca test edilmedi; pilot bunun ilk kontrolüdür. Başarı yüzdesi veya tüm eğitim boyunca sayısal kararlılık garanti edilmez.
