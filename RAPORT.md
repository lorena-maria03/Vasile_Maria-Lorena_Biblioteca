## 1. Întrebarea

**3. Ce features dau cea mai bună clasificare a genului?** · măsura: acuratețea macro (MacroAccuracy)

- Datele: `book-descriptions.csv` (1270 de descrieri, 9 genuri)
- Toate configurațiile folosesc același trainer (`SdcaMaximumEntropy`, un singur fir de execuție, ca rezultatele să fie reproductibile), aceleași date și același split 80/20 (seed 1). Diferă **doar** prin modul de extragere a features din descriere:
  - **C1** (referința): `FeaturizeText` implicit (cuvinte 1-gram + n-grame de caractere de 3)
  - **C2**: doar cuvinte, 1–2 grame (fără n-grame de caractere)
  - **C3**: doar n-grame de caractere de 4 (fără cuvinte)
- Pe lângă evaluarea pe setul de test (20%, ~254 de descrieri), programul face și o cross-validare pe 5 fold-uri, ca diferențele să nu depindă de un singur split.
- Codul: `Biblioteca.ML.Genre/Program.cs` (`dotnet run` în acel folder).

## 2. Rezultatele

Cifrele afișate de program:

| Configurația | Rezultate |
|-|-|
| C1 | MacroAccuracy (test) = 74,5% · MicroAccuracy (test) = 74,7% · MacroAccuracy CV 5 fold = 78,1% ± 2,9% · timp antrenare ≈ 3,4–4,2 s |
| C2 | MacroAccuracy (test) = 73,9% · MicroAccuracy (test) = 74,0% · MacroAccuracy CV 5 fold = 77,9% ± 3,5% · timp antrenare ≈ 0,5 s |
| C3 | MacroAccuracy (test) = 71,9% · MicroAccuracy (test) = 71,7% · MacroAccuracy CV 5 fold = 77,9% ± 3,7% · timp antrenare ≈ 1,4 s |

Acuratețea a ieșit identică în două rulări consecutive; doar timpii variază puțin de la o rulare la alta.

## 3. Concluzia și implementarea

- Configurația aleasă: **C2, doar cuvinte (1–2 grame)** · de ce:
  - În cross-validare, cele trei configurații au practic aceeași acuratețe macro: 77,9–78,1%. Diferența de 0,2 puncte procentuale e mult mai mică decât variația dintre fold-uri (±3%), deci e zgomot. Pe setul de test C3 rămâne puțin în urmă, dar diferențele sunt tot de 1–3 puncte, la ~254 de exemple.
  - Înainte să fixez trainerul pe un singur fir, ordinea configurațiilor se schimba de la o rulare la alta. Asta confirmă că nicio variantă de features nu e clar mai bună.
  - Ce le diferențiază cu adevărat este costul: C2 se antrenează de ~7 ori mai repede decât C1 și produce un vector de features mai mic, pentru că nu mai generează n-gramele de caractere.
  - Regula din program: dintre configurațiile aflate la cel mult 1 punct procentual de cea mai bună acuratețe macro în CV, câștigă cea mai rapidă.
  - Observație: toate variantele se opresc în jurul a 78%. Limita pare să vină din date, nu din features. Descrierile sunt generate după un șablon, cu multe fraze comune („Teme centrale: …”, „Un text captivant pentru orice cititor”). Unele etichete par și greșite; de exemplu, prima descriere (dragon, munți locuiți de pitici) e etichetată „SF”.
- Unde este implementată în aplicație:
  - Modelul câștigător (C2, antrenat pe toate datele) e salvat de `Biblioteca.ML.Genre/Program.cs` și copiat în `Biblioteca/MLModels/GenreClassifier.zip`. Aplicația îl încarcă prin `PredictionEnginePool` (`Biblioteca/Program.cs`).
  - Endpoint-ul `POST /Books/SuggestGenre` (`Biblioteca/Controllers/BooksController.cs`) întoarce primele 3 genuri cu probabilitățile lor. Numele genurilor sunt luate din slot names ale coloanei `Score`.
  - Butonul „Sugerează genul” din pagina Books → Create (`Biblioteca/Views/Books/Create.cshtml`) afișează rezultatul sub forma „Gen1 xx% · Gen2 yy% · Gen3 zz%”.

## 4. Folosirea AI

Am folosit Claude Code (Anthropic) ca asistent pe parcursul proiectului. M-a ajutat să înțeleg cerințele și codul existent, să identific fișierele care trebuiau modificate și să stabilesc structura programului experimental. Am discutat cu el variantele de features și rezultatele obținute și l-am folosit la redactarea acestui raport.

Deciziile, implementarea, rularea locală și verificarea rezultatelor îmi aparțin. Cifrele din raport sunt cele obținute la rulare.
