using TorchSharp;

namespace Llm.Modules;

public class MultiHeadAttentionWrapper : torch.nn.Module<torch.Tensor, torch.Tensor>
{
    private TorchSharp.Modules.ModuleList<CausalAttention> heads;

    public MultiHeadAttentionWrapper(long dIn, long dOut, long contextLength, double dropout, int numHeads, bool qkvBias = false) : base(nameof(MultiHeadAttentionWrapper))
    {
        heads = torch.nn.ModuleList(
            [.. Enumerable.Range(0, numHeads).Select(_ => new CausalAttention(dIn, dOut, contextLength, dropout, qkvBias))]);

        RegisterComponents();
    }

    public override torch.Tensor forward(torch.Tensor x)
    {
        return torch.cat([.. heads.Select(head => head.forward(x))], dim: -1);
    }
}
