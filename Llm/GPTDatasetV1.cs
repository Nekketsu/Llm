using Microsoft.ML.Tokenizers;
using static TorchSharp.torch;
using static TorchSharp.torch.utils.data;

namespace Llm;

public class GPTDatasetV1 : Dataset
{
    private List<Tensor> InputIds { get; } = [];
    private List<Tensor> TargetIds { get; } = [];

    public GPTDatasetV1(string text, Tokenizer tokenizer, int maxLength, int stride)
    {
        var tokenIds = tokenizer.EncodeToIds(text).Select(id => (long)id).ToArray();

        for (var i = 0; i < tokenIds.Length - maxLength; i += stride)
        {
            var inputChunk = tokenIds[i..(i + maxLength)];
            var targetChunk = tokenIds[(i + 1)..(i + maxLength + 1)];
            InputIds.Add(tensor(inputChunk));
            TargetIds.Add(tensor(targetChunk));
        }
    }

    public override long Count => InputIds.Count;

    public override Dictionary<string, Tensor> GetTensor(long index) => new()
    {
        ["InputIds"] = InputIds[(int)index],
        ["TargetIds"] = TargetIds[(int)index]
    };

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            foreach (var t in InputIds)
            {
                t.Dispose();
            }
            foreach (var t in TargetIds)
            {
                t.Dispose();
            }
            InputIds.Clear();
            TargetIds.Clear();
        }
        base.Dispose(disposing);
    }
}