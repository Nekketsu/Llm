using TorchSharp;

namespace Llm.Modules;

public class SelfAttentionV2(long dIn, long dOut, bool qkvBias = false) : torch.nn.Module<torch.Tensor, torch.Tensor>(nameof(SelfAttentionV2))
{
    public TorchSharp.Modules.Linear WQuery { get; private set; } = torch.nn.Linear(dIn, dOut, hasBias: qkvBias);
    public TorchSharp.Modules.Linear WKey { get; private set; } = torch.nn.Linear(dIn, dOut, hasBias: qkvBias);
    public TorchSharp.Modules.Linear WValue { get; private set; } = torch.nn.Linear(dIn, dOut, hasBias: qkvBias);

    public override torch.Tensor forward(torch.Tensor x)
    {
        var keys = WKey.forward(x);
        var queries = WQuery.forward(x);
        var values = WValue.forward(x);

        var attnScores = queries.matmul(keys.T);
        var attnWeights = torch.softmax(
            attnScores / Math.Pow(keys.shape[^1], 0.5), dim: -1
        );
        var contextVec = attnWeights.matmul(values);
        return contextVec;
    }
}
