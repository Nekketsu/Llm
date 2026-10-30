using TorchSharp;

namespace Llm.Modules;

public class SelfAttentionV1(long dIn, long dOut) : torch.nn.Module<torch.Tensor, torch.Tensor>(nameof(SelfAttentionV1))
{
    private torch.Tensor wQuery = torch.nn.Parameter(torch.rand(dIn, dOut));
    private torch.Tensor wKey = torch.nn.Parameter(torch.rand(dIn, dOut));
    private torch.Tensor wValue = torch.nn.Parameter(torch.rand(dIn, dOut));

    public override torch.Tensor forward(torch.Tensor x)
    {
        var keys = x.matmul(wKey);
        var queries = x.matmul(wQuery);
        var values = x.matmul(wValue);

        var attnScores = queries.matmul(keys.T); // Omega
        var attnWeights = torch.softmax(
            attnScores / Math.Pow(keys.shape[^1], 0.5), dim: -1
        );
        var contextVec = attnWeights.matmul(values);
        return contextVec;
    }
}
