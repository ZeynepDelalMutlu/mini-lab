// See https://aka.ms/new-console-template for more information
namespace myMLApp
{
    using System;

    class Program
    {
        static void Main(string[] args)
        {
            // Coffee-time prediction - Regression Model
            Console.WriteLine($"\nCoffee prediction:");
            var coffeePrediction = new CoffePredictionModel();
            coffeePrediction.Predict(coffeePrediction.CreateCoffePredictionModel());
            
            // File paths
            var modelPath = @"C:\Users\myMLApp\LoadModel\Files\adv_inception_v3_Opset16.onnx";
            var imagePath = @"C:\Users\myMLApp\LoadModel\Files\A-Cat.jpg";
            
            // Load model with ML.OnnxRuntime - Image Process
            Console.WriteLine($"\nLoad model with ML.OnnxRuntime:");
            var modelOnnx = new LoadModelOnnxRuntime();
            modelOnnx.LoadModelWithOnnx(modelPath, imagePath);
            
            // Load model with MLContext - Image Process
            Console.WriteLine($"\nLoad model with MLContext:");
            var modelMlNet = new LoadModelMLNet();
            modelMlNet.LoadModelWithMLNet(modelPath, imagePath);
        }
    }
}