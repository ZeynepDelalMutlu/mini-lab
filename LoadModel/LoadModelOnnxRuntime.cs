
// Working version
namespace myMLApp
{
    using System;
    using System.Collections.Generic;

    using Microsoft.ML.OnnxRuntime;
    using Microsoft.ML.OnnxRuntime.Tensors;
    using SixLabors.ImageSharp;
    using SixLabors.ImageSharp.PixelFormats;
    using SixLabors.ImageSharp.Processing;
    using System.Diagnostics;
    using System.Linq;

    public class LoadModelOnnxRuntime
    {
        public void LoadModelWithOnnx(string modelPath, string imagePath)
        {
            try
            {
                // 1. MODEL Load (ONNX Runtime - The fastest way)
                using var session = new InferenceSession(modelPath);
                Console.WriteLine("Model is loaded!");

                // 2. Get the tensor of the image (ImageSharp - NCHW Format)
                Console.WriteLine("Image is being processed...");
                var inputTensor = PrepareImage(imagePath);

                // 3. Model enterance (Python: {"x": input_tensor})
                var inputs = new List<NamedOnnxValue>
                {
                    NamedOnnxValue.CreateFromTensor("x", inputTensor)
                };

                // 4. Warmup: Just to get rid of OS based caching processes statistics
                using (var warmup = session.Run(inputs)) { }

                // 5. BENCHMARK (1000 Iterasyon)
                Console.WriteLine($"1000 prediction processes are started...");
               
                var sw = System.Diagnostics.Process.GetCurrentProcess().TotalProcessorTime;
                for (var i = 0; i < 1000; i++)
                {
                    using var results = session.Run(inputs);
                }
                var after = System.Diagnostics.Process.GetCurrentProcess().TotalProcessorTime;

                // 6. Result
                using var finalResults = session.Run(inputs);
                var probabilities = finalResults.First().AsEnumerable<float>().ToArray();
                var prediction = Array.IndexOf(probabilities, probabilities.Max());

                var totalMilliseconds = (after-sw).TotalMilliseconds;
                var averageInMillisecond = totalMilliseconds / 1000;
                
                Console.WriteLine($"Predicted index: {prediction}");
                Console.WriteLine($"Max Logit: {probabilities.Max():F2}");
                Console.WriteLine($"Total time: {totalMilliseconds:F2} milliseconds");
                Console.WriteLine($"Average time: {averageInMillisecond:F2} milliseconds");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"Error: {ex.Message}");
            }
        }

        /// <summary>
        /// Generate (1, 3, 299, 299) Tensor by using ImageSharp.
        /// </summary>
        public static DenseTensor<float> PrepareImage(string imagePath)
        {
            // Load image as RGB format
            using var image = Image.Load<Rgb24>(imagePath);

            // Inception v3 size (299x299)
            image.Mutate(x => x.Resize(299, 299));

            // NCHW (Batch, Channel, Height, Width) tensor
            var tensor = new DenseTensor<float>(new[] { 1, 3, 299, 299 });

            // Normalize of each pixels and put into Tensor
            image.ProcessPixelRows(accessor =>
            {
                for (var y = 0; y < accessor.Height; y++)
                {
                    var pixelRow = accessor.GetRowSpan(y); // Span<Rgb24>
                    for (var x = 0; x < pixelRow.Length; x++)
                    {
                        ref var pixel = ref pixelRow[x]; // Rgb24

                        // NCHW format
                        tensor[0, 0, y, x] = pixel.R / 255f;
                        tensor[0, 1, y, x] = pixel.G / 255f;
                        tensor[0, 2, y, x] = pixel.B / 255f;
                    }
                }
            });
            return tensor;
        }
    }
}