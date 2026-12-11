using System.Diagnostics;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers;
using Microsoft.ML.Transforms.Text;

// Proiect întrebarea 3: Ce features dau cea mai bună clasificare a genului?
// Măsura: acuratețea macro (MacroAccuracy)
// Cele 3 configurații diferă DOAR prin modul de extragere a features din descriere
// Trainerul (SdcaMaximumEntropy) datele și split-ul sunt identice

var ml = new MLContext(seed: 1);
IDataView data = ml.Data.LoadFromTextFile<BookText>(
    "book-descriptions.csv",
    hasHeader: true, separatorChar: ',', allowQuoting: true);
var split = ml.Data.TrainTestSplit(data, testFraction: 0.2, seed: 1);

var configs = new (string Name, string Description, IEstimator<ITransformer> Features)[]
{
    ("C1", "FeaturizeText implicit (cuvinte 1-gram + n-grame de caractere de 3)",
        ml.Transforms.Text.FeaturizeText("Features", nameof(BookText.Description))),

    ("C2", "doar cuvinte (1-2 grame)",
        ml.Transforms.Text.FeaturizeText("Features", new TextFeaturizingEstimator.Options
        {
            WordFeatureExtractor = new WordBagEstimator.Options { NgramLength = 2, UseAllLengths = true },
            CharFeatureExtractor = null
        }, nameof(BookText.Description))),

    ("C3", "doar n-grame de caractere (4-grame)",
        ml.Transforms.Text.FeaturizeText("Features", new TextFeaturizingEstimator.Options
        {
            WordFeatureExtractor = null,
            CharFeatureExtractor = new WordBagEstimator.Options { NgramLength = 4, UseAllLengths = false }
        }, nameof(BookText.Description))),
};

IEstimator<ITransformer> BuildPipeline(IEstimator<ITransformer> features) =>
    ml.Transforms.Conversion.MapValueToKey("Label", nameof(BookText.Genre))
        .Append(features)
        .Append(ml.MulticlassClassification.Trainers.SdcaMaximumEntropy(
            new SdcaMaximumEntropyMulticlassTrainer.Options
            {
                LabelColumnName = "Label",
                FeatureColumnName = "Features",
                NumberOfThreads = 1   // un singur fir => rezultate identice la fiecare rulare
            }))
        .Append(ml.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

var results = new List<(string Name, double Macro, double Micro, double CvMacro, double CvStd, long Ms)>();

foreach (var c in configs)
{
    var pipeline = BuildPipeline(c.Features);

    // 1) Split fix 80/20: antrenare + evaluare pe setul de test
    var sw = Stopwatch.StartNew();
    var model = pipeline.Fit(split.TrainSet);
    sw.Stop();
    var m = ml.MulticlassClassification.Evaluate(model.Transform(split.TestSet));

    // 2) Cross-validare pe 5 fold-uri pe toate datele (rezultat mai stabil)
    var cv = ml.MulticlassClassification.CrossValidate(data, pipeline, numberOfFolds: 5, seed: 1);
    var cvMacro = cv.Select(f => f.Metrics.MacroAccuracy).ToArray();
    double mean = cvMacro.Average();
    double std = Math.Sqrt(cvMacro.Select(x => (x - mean) * (x - mean)).Average());

    results.Add((c.Name, m.MacroAccuracy, m.MicroAccuracy, mean, std, sw.ElapsedMilliseconds));

    Console.WriteLine($"{c.Name}: {c.Description}");
    Console.WriteLine($"    Test 20%:  MacroAccuracy = {m.MacroAccuracy:P1}, MicroAccuracy = {m.MicroAccuracy:P1}, " +
                      $"timp antrenare = {sw.ElapsedMilliseconds} ms");
    Console.WriteLine($"    CV 5 fold: MacroAccuracy = {mean:P1} ± {std:P1}");
    Console.WriteLine();
}

Console.WriteLine("| Configurația | MacroAccuracy (test) | MicroAccuracy (test) | MacroAccuracy CV 5 fold | Timp antrenare |");
Console.WriteLine("|-|-|-|-|-|");
foreach (var r in results)
    Console.WriteLine($"| {r.Name} | {r.Macro:P1} | {r.Micro:P1} | {r.CvMacro:P1} ± {r.CvStd:P1} | {r.Ms} ms |");
Console.WriteLine();

// Câștigătoarea: dintre configurațiile aflate la cel mult 1 punct procentual de cea mai bună
// acuratețe macro în CV (diferențe mult sub abaterea standard dintre fold-uri deci zgomot)
// o alegem pe cea care se antrenează cel mai repede
double bestCv = results.Max(r => r.CvMacro);
var best = results.Where(r => bestCv - r.CvMacro <= 0.01).OrderBy(r => r.Ms).First();
var bestConfig = configs.First(c => c.Name == best.Name);
Console.WriteLine($"Câștigătoare: {best.Name} ({bestConfig.Description})");

// Modelul final: configurația câștigătoare antrenată pe toate datele
var finalModel = BuildPipeline(bestConfig.Features).Fit(data);
ml.Model.Save(finalModel, data.Schema, "GenreClassifier.zip");
Console.WriteLine("Model salvat: GenreClassifier.zip (copiați-l în Biblioteca/MLModels/)");

public class BookText
{
    [LoadColumn(0)] public string Description { get; set; } = "";
    [LoadColumn(1)] public string Genre { get; set; } = "";
}

public class GenrePrediction
{
    [ColumnName("PredictedLabel")] public string Genre { get; set; } = "";
    public float[] Score { get; set; } = [];
}
