# Credit Card Fraud Detection

Wykrywanie oszustw na kartach kredytowych na silnie niezbalansowanym
zbiorze danych, z porównaniem strategii radzenia sobie z niezbalansowaniem klas,
dostrojeniem progu decyzyjnego pod kątem kosztu błędów oraz analizą wyjaśnialności
SHAP.

## Problem

Fraud detection to naturalnie zadanie silnie niezbalansowane, fraudy stanowią
ułamek procenta wszystkich transakcji. W takim ustawieniu accuracy jest metryką
myślącą: model zgadujący zawsze "non-fraud" osiągnąłby >99% accuracy, będąc
całkowicie bezużytecznym. Projekt świadomie skupia się na Precision, Recall,
F1 i PR-AUC jako metrykach właściwych dla tego problemu.

## Dane

[Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) —
284 807 transakcji, 30 cech (V1-V28 to anonimizowane komponenty PCA, plus `Time`
i `Amount`), 492 fraudy (~0,17%). Cechy V1-V28 są zanonimizowane ze względu na
poufność danych — ograniczenie to opisane jest w sekcji Ograniczenia.

## Metodologia

1. **EDA:** sprawdzenie duplikatów (usunięte przed splitem), rozkładu klas,
   charakterystyki kwot transakcji fraud vs non-fraud, wzorca godzinowego.
2. **Feature engineering:** `Hour` wyliczone z `Time` (pora dnia zamiast
   surowej pozycji czasowej w zbiorze); `Time` odrzucone z cech modelu.
3. **Split i skalowanie:** stratyfikowany podział 80/20, `StandardScaler`
   dopasowany wyłącznie na zbiorze treningowym.
4. **Porównanie trzech wariantów Random Forest:** baseline (bez balansowania),
   `class_weight='balanced'`, SMOTE (resampling wyłącznie wew. pipeline,
   żeby uniknąć wycieku do walidacji).
5. **Tuning progu decyzyjnego:** próg dobrany na walidacji wydzielonej
   z train (nie z test), maksymalizujący F1.
6. **Wyjaśnialność:** SHAP TreeExplainer: globalna ważność cech oraz
   lokalne wyjaśnienia dla konkretnych transakcji (w tym przeoczonego fraudu).

## Wyniki

| Wariant | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|
| Baseline (brak balansowania) | 0,958 | 0,726 | 0,826 | 0,792 | 0,924 |
| `class_weight='balanced'` | 0,958 | 0,726 | 0,826 | 0,813 | 0,939 |
| SMOTE | 0,913 | 0,768 | 0,834 | 0,801 | 0,960 |

**Model finalny:** RF + `class_weight='balanced'`, próg dostrojony do **0,41**
(zamiast domyślnego 0,5):

| Metryka | Wartość |
|---|---|
| Precision | 0,930 |
| Recall | 0,747 |
| F1 | 0,830 |
| PR-AUC | 0,813 |
| ROC-AUC | 0,939 |

Na zbiorze testowym (56 726 transakcji, 95 fraudów): **71 fraudów wykrytych
poprawnie, 24 przeoczone, 5 fałszywych alarmów** na 56 651 legalnych transakcji
(FPR ≈ 0,009%).

## Interpretacja wyników

**Interpretacja wyników:** Przy progu 0,41 model przepuszcza tylko 5 fałszywych
alarmów na 56 651 legalnych transakcji (FPR = 0,009%).
Kosztem tego jest 24 przeoczone fraudy (Recall 0,747),
około jeden na cztery fraudy przechodzi niezauważony.
Wybór był świadomy, podniesienie recall (np. przez SMOTE, gdzie wyniósł 0,768)
kosztowałoby więcej fałszywych alarmów,
tym samym więcej pracy ręcznej weryfikacji przy niewielkim zysku wykrywalności.

Fakt, że baseline i class_weight dały identyczne Precision/Recall/F1
przy domyślnym progu 0,5, mimo różnych PR-AUC,
pokazuje, że class_weight nie zmienił twardych decyzji modelu
przy tym konkretnym progu, a tylko poprawił jakość samego rankingu.
Dopiero dostrojenie progu dało realnie lepszy kompromis Precision/Recall.

**Interpretacja SHAP:** Model opiera decyzje głównie na cechachV14, V12, V3, V4, V10 i V11,
co ważne w finansach, bo model ma stabilny wzorzec rozumowania.
Jednocześnie przykład przeoczonego fraudu pokazał wady tego wzorca
pojedyncza cecha (V11) o nietypowej dla fraudu wartości miała większą wagę
niż kilka słabszych sygnałów wskazujących na fraud.
Sugeruje to, że model jest podatny na mniej typowe przypadki.

**Ważne zastrzeżenie:** cechy V1-V28 to zanonimizowane komponenty PCA - SHAP
pokazuje *które* cechy są ważne i *jak silnie*, ale nie pozwala zinterpretować
tego w kategoriach biznesowych (np. "wysoka kwota", "nietypowa lokalizacja").
Wyjaśnialność jest tu ograniczona do poziomu statystycznego, nie merytorycznego.

## Jak uruchomić

```bash
pip install -r requirements.txt

python predict.py --input sample_transaction.json --models-dir models
```

Wejściem jest plik JSON z pojedynczą transakcją zawierającą wszystkie cechy
użyte przy treningu (V1-V28, `Amount`, `Hour`) — przykład w `sample_transaction.json`.
`Hour` musi być wyliczone przed wywołaniem (`(Time % 86400) // 3600`) — skrypt
zakłada gotowy, w pełni przetworzony rekord, nie surowe dane transakcji.

Pełny pipeline (EDA, trening, porównanie wariantów, SHAP) znajduje się
w `notebooks/credit_card_fraud_detection.ipynb`.

## Możliwe rozszerzenia

- Test XGBoost/LightGBM i pełne strojenie hiperparametrów.
- SMOTE jako alternatywa dla `class_weight`, jeśli priorytetem jest maksymalizacja recall.
- API (FastAPI) do serwowania predykcji w czasie rzeczywistym.

## Autor

Tomasz Skwara