using Llm.Modules;
using System.Globalization;
using TorchSharp;

CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("en-US");
torch.TensorStringStyle = TensorStringStyle.Numpy;
Console.OutputEncoding = System.Text.Encoding.UTF8;

var filePath = "the-veredict.txt";

if (!Path.Exists(filePath))
{
    var url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt";
    var httpClient = new HttpClient();

    using var httpStream = await httpClient.GetStreamAsync(url);
    using var fileStream = File.Create(filePath);
    await httpStream.CopyToAsync(fileStream);
}

var rawText = await File.ReadAllTextAsync(filePath);

//var vocabSize = 50257;
//var outputDim = 256;
//var tokenEmbeddingLayer = torch.nn.Embedding(vocabSize, outputDim);
//var maxLength = 4;

//var dataloader = GPTDataLoaderFactory.CreateDataloaderV1(
//    rawText, batchSize: 8, maxLength: maxLength,
//    stride: maxLength, shuffle: false);


var inputs = torch.tensor(new float[,]
    {{0.43f, 0.15f, 0.89f},  // Your     (x^1)
     {0.55f, 0.87f, 0.66f},  // journey  (x^2)
     {0.57f, 0.85f, 0.64f},  // starts   (x^3)
     {0.22f, 0.58f, 0.33f},  // with     (x^4)
     {0.77f, 0.25f, 0.10f},  // one      (x^5)
     {0.05f, 0.80f, 0.55f}}  // step     (x^6)
);

var batch = torch.stack([inputs, inputs], dim: 0);

torch.manual_seed(123);
var (batchSize, contextLength, dIn) = (batch.shape[0], batch.shape[1], batch.shape[2]);
var dOut = 2;
var mha = new MultiHeadAttention(dIn, dOut, contextLength, 0.0, numHeads: 2);
var contextVecs = mha.forward(batch);
Console.WriteLine(contextVecs.str());
Console.WriteLine($"context_vecs.shape: [{string.Join(", ", contextVecs.shape)}]");