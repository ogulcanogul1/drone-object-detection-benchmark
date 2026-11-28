# P1-6 Hata Analizi (`e005_baseline`, val seti)

- **TP:** 15,635 | **FN (Kaçırılan):** 23,124
- **FP Kırılımı:** Konum=2,948, Arka plan=2,753, Sınıf=3,318 (Ignored içi sayılmayan: 667)
- **Kritik Bulgu:** Kaçırılan tüm nesnelerin **%84.4**'i `< 32 px` (küçük nesne)!

## Boyuta Göre Recall

| Boyut | Toplam GT | Yakalanan (TP) | Recall (%) |
| :--- | ---: | ---: | ---: |
| <16 px | 11,950 | 1,503 | %12.6 |
| 16-32 px | 14,625 | 5,566 | %38.1 |
| 32-96 px | 11,116 | 7,634 | %68.7 |
| >96 px | 1,068 | 932 | %87.3 |
