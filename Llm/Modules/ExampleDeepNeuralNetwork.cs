using TorchSharp;

namespace Llm.Modules;

public class ExampleDeepNeuralNetwork : torch.nn.Module<torch.Tensor, torch.Tensor>
{
    private bool useShortcut;
    private TorchSharp.Modules.ModuleList<TorchSharp.Modules.Sequential> layers;

    public ExampleDeepNeuralNetwork(int[] layerSizes, bool useShortcut) : base(nameof(ExampleDeepNeuralNetwork))
    {
        this.useShortcut = useShortcut;
        layers = torch.nn.ModuleList([
            torch.nn.Sequential(torch.nn.Linear(layerSizes[0], layerSizes[1]), new GELU()),
            torch.nn.Sequential(torch.nn.Linear(layerSizes[1], layerSizes[2]), new GELU()),
            torch.nn.Sequential(torch.nn.Linear(layerSizes[2], layerSizes[3]), new GELU()),
            torch.nn.Sequential(torch.nn.Linear(layerSizes[3], layerSizes[4]), new GELU()),
            torch.nn.Sequential(torch.nn.Linear(layerSizes[4], layerSizes[5]), new GELU()),
        ]);
        RegisterComponents();
    }

    public override torch.Tensor forward(torch.Tensor x)
    {
        foreach (var layer in layers)
        {
            var layerOutput = layer.forward(x);
            if (useShortcut && x.shape.SequenceEqual(layerOutput.shape))
            {
                x += layerOutput;
            }
            else
            {
                x = layerOutput;
            }
        }
        return x;
    }
}
