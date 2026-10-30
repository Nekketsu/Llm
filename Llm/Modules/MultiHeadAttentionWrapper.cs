using TorchSharp;

namespace Llm.Modules;

public class MultiHeadAttentionWrapper(long dIn, long dOut, long contextLength, double dropout, int numHeads, bool qkvBias = false) : torch.nn.Module<torch.Tensor, torch.Tensor>(nameof(MultiHeadAttentionWrapper))
{
    private TorchSharp.Modules.ModuleList<CausalAttention> heads = torch.nn.ModuleList(
        [.. Enumerable.Repeat(new CausalAttention(dIn, dOut, contextLength, dropout, qkvBias), numHeads)]);

    public override torch.Tensor forward(torch.Tensor x)
    {
        return torch.cat([.. heads.Select(head => head.forward(x))], dim: -1);
    }
}
