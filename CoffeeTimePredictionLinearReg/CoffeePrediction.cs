/// Author: Zeynep Delal Mutlu
/// February 2026
/// Best time for coffee prediction.
/// Model: Linear Regression

namespace myMLApp
{
    using Microsoft.ML.Data;

    // This class represents the result of the model.
    public class CoffeePrediction
    {
        [ColumnName("Score")] // The name of the result of linear regression is "Score".
        public float PredictedCoffeeTime { get; set; }
    }
}
