using Llm;
using TorchSharp;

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

var vocabSize = 50257;
var outputDim = 256;
var tokenEmbeddingLayer = torch.nn.Embedding(vocabSize, outputDim);
var maxLength = 4;

var dataloader = GPTDataLoaderFactory.CreateDataloaderV1(
    rawText, batchSize: 8, maxLength: maxLength,
    stride: maxLength, shuffle: false);

var dataIter = dataloader.GetEnumerator();
dataIter.MoveNext();
var (inputs, targets) = (dataIter.Current["InputIds"], dataIter.Current["TargetIds"]);
Console.WriteLine($"Token IDs:\n{inputs.ToPythonString<int>()}");
Console.WriteLine($"\nInputs shape:\n{inputs.shape.ToPythonString()}");

Console.WriteLine();
var tokenEmbeddings = tokenEmbeddingLayer.call(inputs);
Console.WriteLine(tokenEmbeddings.shape.ToPythonString());

var contextLength = maxLength;
var posEmbeddingLayer = torch.nn.Embedding(contextLength, outputDim);
var posEmbeddings = posEmbeddingLayer.call(torch.arange(contextLength));
Console.WriteLine(posEmbeddings.shape.ToPythonString());

var inputEmbeddings = tokenEmbeddings + posEmbeddings;
Console.WriteLine(inputEmbeddings.shape.ToPythonString());