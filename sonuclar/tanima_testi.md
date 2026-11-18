# Hayvan tanıma testi

Kayıt: hayvan başına 5 fotoğraf, kalanlar test. 20 farklı rastgele bölmenin ortalaması.
Sadece aynı türdeki (kedi/köpek) kayıtlar arasında seçim yapılır.

| Hayvan | Tür | Kullanılabilir fotoğraf |
|---|---|---|
| Bo | dog | 19 |
| Commander | dog | 27 |
| Gladstone | cat | 25 |
| Larry | cat | 16 |

| YOLO özelliği payı | Renk payı | Doğruluk |
|---|---|---|
| 0.00 | 1.00 | %89.2 |
| 0.25 | 0.75 | %89.7 |
| 0.50 | 0.50 | %88.9 |
| 0.75 | 0.25 | %84.0 |
| 1.00 | 0.00 | %65.7 |

**Seçilen:** YOLO payı 0.25, doğruluk %89.7

**Bilinmeyen eşiği:** 0.636 (doğru eşleşmelerin %95'i bunun üstünde). Kayıtlı olmayan bir hayvan bu eşikle %32 oranında doğru şekilde 'Bilinmeyen' sayılıyor.