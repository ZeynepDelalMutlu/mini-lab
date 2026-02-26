/// Author: Zeynep Delal Mutlu
/// February 2026
/// Best time for coffee prediction.
/// Model: Linear Regression

namespace myMLApp
{
    using System;
    using System.Collections.Generic;

    using Microsoft.ML;

    public class CoffePredictionModel
    {
        MLContext mlContext = new MLContext();

        public PredictionEngine<CoffeeData, CoffeePrediction> CreateCoffePredictionModel()
        {
            // A little dataset is about to train the model.
            var trainingData = new List<CoffeeData>
            {
                // Monday: Early wake up, many meetings -> early coffee
                new CoffeeData { DayOfWeek = 1, WakeUpTime = 7.0f, MeetingCount = 5, TimeDifference = 0.5f },
                new CoffeeData { DayOfWeek = 2, WakeUpTime = 7.5f, MeetingCount = 2, TimeDifference = 1.0f },
                // Saturday: Late wake up, no meetings -> late coffee
                new CoffeeData { DayOfWeek = 6, WakeUpTime = 10.0f, MeetingCount = 0, TimeDifference = 1.5f }, 
                new CoffeeData { DayOfWeek = 7, WakeUpTime = 11.0f, MeetingCount = 0, TimeDifference = 2.5f }
            };
            
            var dataView = this.mlContext.Data.LoadFromEnumerable(trainingData);
            
            // Pipeline (Training pipeline)
            var pipeline = this.mlContext.Transforms.Concatenate(
                    "Features", 
                    new[] { "DayOfWeek", "WakeUpTime", "MeetingCount" })
                .Append(this.mlContext.Regression.Trainers.Sdca(
                    labelColumnName: "TimeDifference", 
                    maximumNumberOfIterations: 100));
            
            // Training
            var model = pipeline.Fit(dataView);
            
            // Predict
            var predictionEngine = this.mlContext.Model.CreatePredictionEngine<CoffeeData, CoffeePrediction>(model);

            return predictionEngine;
        }

        public void Predict(PredictionEngine<CoffeeData, CoffeePrediction> model)
        {
            // Test
            var testInput = new CoffeeData { DayOfWeek = 3, WakeUpTime = 8.0f, MeetingCount = 2 };
            var prediction = model.Predict(testInput);
            
            // Print the prediction result:
            Console.WriteLine($"Scenario: Wednesday, 08:00 Wakeup, 2 Meetings");
            Console.WriteLine($"Suggested coffee time: {(testInput.WakeUpTime + prediction.PredictedCoffeeTime):0.00}");
        }
    }
}
