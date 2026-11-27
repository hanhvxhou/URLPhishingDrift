### E8b - chi phi cap nhat (seed 0; thoi gian gom sinh bien the/distill, khong gom danh gia)

Train tich luy o buoc cuoi: 262,389 dong; trung binh moi quy: 10,496 dong.
est_sec_final_step: U1 = toc do do duoc x du lieu tich luy cuoi; chinh sach khac ~ khong doi theo t.

| model | policy | steps_measured | rows_per_update | sec_per_update | sec_per_1k_rows | gpu_peak_mb | buffer_urls | est_sec_final_step | rows_final_step |
|---|---|---|---|---|---|---|---|---|---|
| XGBoost | U1 cumulative | 1-3 | 14,408 | 0.3 | 0.02 | - | 0 | 5 | 262,389 |
| CNN-BiLSTM | U1 cumulative | 1-3 | 14,408 | 3.4 | 0.25 | 1,729 | 0 | 65 | 262,389 |
| CNN-BiLSTM | U3 fine-tune | 1-3 | 4,233 | 0.4 | 0.09 | 1,727 | 0 | 0 | ~4,233 |
| CNN-BiLSTM | U4 replay | 1-3 | 9,233 | 0.7 | 0.08 | 1,727 | 5000 | 1 | ~9,233 |
| CNN-BiLSTM | U5 EWC | 1-3 | 4,233 | 16.7 | 3.98 | 1,735 | 0 | 17 | ~4,233 |
| CNN-BiLSTM | U8 adv. FT | 1-3 | 6,234 | 0.7 | 0.10 | 1,727 | 0 | 1 | ~6,234 |
| CNN-BiLSTM | RACL-URL | 1-3 | 12,209 | 1.9 | 0.15 | 2,252 | 5000 | 2 | ~12,209 |
| DistilBERT | U1 cumulative | 1-3 | 14,408 | 24.2 | 1.68 | 3,033 | 0 | 442 | 262,389 |
| DistilBERT | U3 fine-tune | 1-3 | 4,233 | 3.7 | 0.87 | 2,772 | 0 | 4 | ~4,233 |
| DistilBERT | U4 replay | 1-3 | 9,233 | 7.8 | 0.84 | 2,771 | 5000 | 8 | ~9,233 |
| DistilBERT | U5 EWC | 1-3 | 4,233 | 6.9 | 1.63 | 3,544 | 0 | 7 | ~4,233 |
| DistilBERT | U8 adv. FT | 1-3 | 6,234 | 5.5 | 0.88 | 2,773 | 0 | 6 | ~6,234 |
| DistilBERT | RACL-URL | 1-3 | 12,209 | 16.6 | 1.36 | 3,564 | 5000 | 17 | ~12,209 |
