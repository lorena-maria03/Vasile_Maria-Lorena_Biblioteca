using Microsoft.ML.Data;

namespace Biblioteca.Models;

// Clasele modelului de clasificare a genului (antrenat în Biblioteca.ML.Genre, Î4-M2)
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
