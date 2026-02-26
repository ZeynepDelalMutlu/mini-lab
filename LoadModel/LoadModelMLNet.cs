
// Working version
namespace myMLApp
{
    using Microsoft.ML;
    using Microsoft.ML.Data;
    using Microsoft.ML.Transforms.Image;
    using System;
    using System.Collections.Generic;
    using System.Linq;

    class LoadModelMLNet
    {
        public void LoadModelWithMLNet(string modelPath, string imagePath)
        {
            try
            {
                // 1. MODEL LOAD (Microsoft.ML)
                var mlContext = new MLContext();
                Console.WriteLine("Model is loaded!");

                // 1. PIPELINE
                var pipeline = mlContext.Transforms.LoadImages(
                        "image_object", 
                        "", 
                        "ImagePath")
                    
                    .Append(mlContext.Transforms.ResizeImages(
                        "image_object", 
                        299, 
                        299, 
                        "image_object"))
                    
                    .Append(mlContext.Transforms.ExtractPixels(
                        outputColumnName: "x",
                        inputColumnName: "image_object",
                        outputAsFloatArray: true,
                        orderOfExtraction: ImagePixelExtractingEstimator.ColorsOrder.ARGB, // R-G-B 
                        interleavePixelColors: false, // Important: NHWC -> NCHW (chanel by chanel)
                        offsetImage: 0, // (Pixel - Offset) * Scale for some specific models such as ResNet
                        scaleImage: 1 / 255f // A mean value of a pixel
                    ))
                    
                    .Append(mlContext.Transforms.ApplyOnnxModel(
                        modelFile: modelPath,
                        outputColumnNames: new[] { "875" },
                        inputColumnNames: new[] { "x" }));

                // 2. Connect the schema
                var dataView = mlContext.Data.LoadFromEnumerable(new List<ImageInput>());
                var model = pipeline.Fit(dataView);
                var predictionEngine = mlContext.Model.CreatePredictionEngine<ImageInput, ImagePrediction>(model);
                
                // 3. Predict
                var result = new  ImagePrediction();
                
                predictionEngine.Predict(new ImageInput { ImagePath = imagePath }); // Warmup: Just to get rid of OS based caching processes statistics 

                Console.WriteLine($"1000 prediction processes are started...");
                
                var sw = System.Diagnostics.Process.GetCurrentProcess().TotalProcessorTime;
                for (var i = 0; i < 1000; i++)
                {
                    result = predictionEngine.Predict(new ImageInput { ImagePath = imagePath });
                }
                var after = System.Diagnostics.Process.GetCurrentProcess().TotalProcessorTime;
                
                var totalMilliseconds = (after-sw).TotalMilliseconds;
                var averageInMillisecond = totalMilliseconds / 1000;
                
                Console.WriteLine($"Predicted index: {Array.IndexOf(result.Score, result.Score.Max())}");
                Console.WriteLine($"Max logit: {result.Score.Max()}"); // Raw score
                Console.WriteLine($"Total time: {totalMilliseconds:F2} milliseconds");
                Console.WriteLine($"Average time: {averageInMillisecond:F2} milliseconds");

            }
            catch (Exception ex)
            {
                Console.WriteLine($"Error: {ex.Message}");
            }
        }
    }
    public class ImageInput()
    {
        public string ImagePath { get; set; }
    }    
    
    public class ImagePrediction()
    {
        [ColumnName("875")]
        public float[] Score { get; set; }
    }
}