using TorchSharp;

namespace Llm.Modules;

public class SelfAttentionV1 : torch.nn.Module<torch.Tensor, torch.Tensor>
{
    private torch.Tensor wQuery;
    private torch.Tensor wKey;
    private torch.Tensor wValue;

    public SelfAttentionV1(long dIn, long dOut) : base(nameof(SelfAttentionV1))
    {
        wQuery = torch.nn.Parameter(torch.rand(dIn, dOut));
        wKey = torch.nn.Parameter(torch.rand(dIn, dOut));
        wValue = torch.nn.Parameter(torch.rand(dIn, dOut));

        RegisterComponents();
    }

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
