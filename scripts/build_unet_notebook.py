"""Verilen başlangıç defterini uyarlar → ``UNet_Starter.ipynb``.

Mimari, veri, kayıp, eğitim ve tahmin hücreleri DEĞİŞTİRİLMEZ. Yapılan uyarlamalar:
  1. SON_BES = '29001' (seed 31027).
  2. Donanım kaydı: ``hardware.json`` (GPU adı, sürümler, en yüksek bellek).
  3. Kare başına tahmin süresi: ``timing.csv`` (ölçekleme + yama + ileri geçiş + birleştirme).
"""
import copy

import _bootstrap  # noqa: F401
import nbformat
from nucseq import config

SRC = config.ROOT / "UNet_Starter_v2.ipynb"
DST = config.ROOT / "UNet_Starter.ipynb"

HARDWARE = '''# Uyarlama: donanım ve süre kaydı (eğitim koduna dokunmaz)
import platform, sys
hardware=dict(device=str(device),gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,
              cpu=platform.processor() or platform.machine(),cpu_count=os.cpu_count(),python=sys.version.split()[0],
              torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,batch=BS,
              peak_memory_mb=round(torch.cuda.max_memory_allocated()/2**20,1) if device.type=='cuda' else None,
              epochs_run=len(history),training_seconds=history[-1]['seconds'])
(OUT/'hardware.json').write_text(json.dumps(hardware,indent=2),encoding='utf-8')
timing=[]
predict(read(files(*val_keys[0])[0]))  # ısınma
for k in val_keys:
    x=read(files(*k)[0])
    if device.type=='cuda': torch.cuda.synchronize()
    t0=time.perf_counter()
    predict(x)
    if device.type=='cuda': torch.cuda.synchronize()
    timing.append(dict(sequence=k[0],frame=k[1],ms=round((time.perf_counter()-t0)*1000,3)))
save_csv('timing.csv',timing)
print(hardware)
print('Ortalama tahmin süresi (ms/kare):',round(float(np.mean([t['ms'] for t in timing])),2))'''


def main() -> None:
    nb = nbformat.read(SRC, as_version=4)
    src = copy.deepcopy(nb)
    for c in nb.cells:
        if c.cell_type == "code":
            c.outputs, c.execution_count = [], None
            if "SON_BES = '00000'" in c.source:
                c.source = c.source.replace("SON_BES = '00000'  # Kendi numaranızın son beş hanesini metin olarak girin.",
                                            "SON_BES = '29001'  # Öğrenci no 264329001 -> seed 31027")
    i = next(k for k, c in enumerate(nb.cells) if c.source.startswith("## 9."))
    md = nbformat.v4.new_markdown_cell("## 8b. Donanım ve süre kaydı\nUyarlama: rapor için donanım bilgisi ve kare başına tahmin süresi.")
    code = nbformat.v4.new_code_cell(HARDWARE)
    md["id"], code["id"] = "uyarlama-md", "uyarlama-code"
    nb.cells[i:i] = [md, code]
    changed = sum(a.source not in {b.source for b in nb.cells} for a in src.cells)
    assert changed == 1, "Yalnız yapılandırma hücresi değişmeli"
    nb.metadata["accelerator"] = "GPU"
    nb.metadata.setdefault("colab", {})["gpuType"] = "T4"
    nbformat.validate(nb)
    nbformat.write(nb, DST)
    print("yazıldı:", DST.name)


if __name__ == "__main__":
    main()
