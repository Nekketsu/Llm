using System.Diagnostics;
using TorchSharp;

namespace Llm.Modules;

public class MultiHeadAttention : torch.nn.Module<torch.Tensor, torch.Tensor>
{
    public long DOut { get; }
    public long NumHeads { get; }
    public long HeadDim { get; }
    public TorchSharp.Modules.Linear WQuery { get; set; }
    public TorchSharp.Modules.Linear WKey { get; set; }
    public TorchSharp.Modules.Linear WValue { get; set; }
    public TorchSharp.Modules.Linear OutProj { get; set; }
    public TorchSharp.Modules.Dropout Dropout { get; set; }
    private torch.Tensor mask;

    public MultiHeadAttention(long dIn, long dOut, long contextLength, double dropout, int numHeads, bool qkvBias = false) : base(nameof(MultiHeadAttention))
    {
        Debug.Assert(dOut % numHeads == 0, $"{nameof(dOut)} must be divisible by ${nameof(numHeads)}");

        DOut = dOut;
        NumHeads = numHeads;
        HeadDim = dOut / numHeads;
        WQuery = torch.nn.Linear(dIn, dOut, hasBias: qkvBias);
        WKey = torch.nn.Linear(dIn, dOut, hasBias: qkvBias);
        WValue = torch.nn.Linear(dIn, dOut, hasBias: qkvBias);
        OutProj = torch.nn.Linear(dOut, dOut);
        Dropout = torch.nn.Dropout(dropout);
        mask = torch.triu(torch.ones(contextLength, contextLength), diagonal: 1);
        register_buffer("mask", mask);

        RegisterComponents();
    }

    public override torch.Tensor forward(torch.Tensor x)
    {
        var (b, numTokens, dIn) = (x.shape[0], x.shape[1], x.shape[2]);
        var keys = WKey.forward(x);
        var queries = WQuery.forward(x);
        var values = WValue.forward(x);

        keys = keys.view(b, numTokens, NumHeads, HeadDim);
        values = values.view(b, numTokens, NumHeads, HeadDim);
        queries = queries.view(b, numTokens, NumHeads, HeadDim);

        keys = keys.transpose(1, 2);
        queries = queries.transpose(1, 2);
        values = values.transpose(1, 2);

        var attnScores = queries.matmul(keys.transpose(2, 3));
        var maskBool = mask.@bool()[..(int)numTokens, ..(int)numTokens];

        attnScores.masked_fill_(maskBool, float.NegativeInfinity);

        var attnWeights = torch.softmax(attnScores / Math.Pow(keys.shape[^1], 0.5), dim: -1);
        attnWeights = Dropout.forward(attnWeights);

        var contextVec = attnWeights.matmul(values).transpose(1, 2);

        contextVec = contextVec.contiguous().view(b, numTokens, DOut);
        contextVec = OutProj.forward(contextVec);
        return contextVec;
    }
}
