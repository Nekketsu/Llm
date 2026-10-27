using TorchSharp.Modules;

namespace Llm;

public static class PythonExtensions
{
    private static string ToString(object? value) => value switch
    {
        float f => f.ToString("F4"),
        _ => value?.ToString() ?? string.Empty
    };

    extension(Dictionary<string, TorchSharp.torch.Tensor> source)
    {
        public string ToPythonString()
        {
            var inputIds = source["InputIds"];
            var targetIds = source["TargetIds"];

            return $"[({inputIds.ToPythonString<int>()}), ({targetIds.ToPythonString<int>()})";
        }
    }

    extension<T>(TorchSharp.torch.Tensor source) where T : unmanaged
    {
        public string ToPythonString()
        {
            var array = source.data<T>().ToNDArray();
            var arrayText = string.Join($",{Environment.NewLine}       ", Enumerable.Range(0, array.GetLength(0))
                .Select(i => $"[{string.Join(", ", Enumerable.Range(0, array.GetLength(1))
                    .Select(j => ToString(array.GetValue(i, j))))}]"));

            return $"tensor([{arrayText}])";
        }
    }

    extension<T>(IEnumerable<T> source)
    {
        public string ToPythonString()
        {
            return $"[{string.Join(", ", source)}]";
        }
    }

    extension<T>(Parameter source) where T : unmanaged
    {
        public string ToPythonString()
        {
            return $"Parameter containing:{Environment.NewLine}{source.real.ToPythonString<T>()}, required_grad={source.requires_grad}";
        }
    }
}
