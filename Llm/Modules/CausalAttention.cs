using TorchSharp;

namespace Llm.Modules;

public class CausalAttention : torch.nn.Module<torch.Tensor, torch.Tensor>
{
    public long DOut { get; }
    public TorchSharp.Modules.Linear WQuery { get; private set; }
    public TorchSharp.Modules.Linear WKey { get; private set; }
    public TorchSharp.Modules.Linear WValue { get; private set; }
    public TorchSharp.Modules.Dropout Dropout { get; }
    private torch.Tensor mask;

    public CausalAttention(long dIn, long dOut, long contextLength, double dropout, bool qkvBias = false) : base(nameof(CausalAttention))
    {
        DOut = dOut;
        WQuery = torch.nn.Linear(dIn, dOut, hasBias: qkvBias);
        WKey = torch.nn.Linear(dIn, dOut, hasBias: qkvBias);
        WValue = torch.nn.Linear(dIn, dOut, hasBias: qkvBias);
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

        var attnScores = queries.matmul(keys.transpose(1, 2));
        attnScores.masked_fill_(mask.@bool()[..(int)numTokens, ..(int)numTokens], float.NegativeInfinity);
        var attnWeights = torch.softmax(attnScores / Math.Pow(keys.shape[^1], 0.5), dim: -1);
        attnWeights = Dropout.forward(attnWeights);

        var contextVec = attnWeights.matmul(values);
        return contextVec;
    }
}
