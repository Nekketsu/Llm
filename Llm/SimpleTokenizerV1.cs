using System.Text.RegularExpressions;

public partial class SimpleTokenizerV1
{
    [GeneratedRegex(@"([,.:;?_!""())\']|--|\s)")]
    private static partial Regex SpacesAndPunctuation { get; }

    [GeneratedRegex(@"\s+(?<punctuation>[,.?!""()\'])")]
    private static partial Regex SpacesBeforePunctuation { get; }

    private Dictionary<string, int> stringToInt;
    private Dictionary<int, string> intToString;

    public SimpleTokenizerV1(string rawText)
    {
        var preprocessed = Preprocess(rawText);

        var vocab = preprocessed
            .Order(StringComparer.Ordinal)
            .Distinct()
            .Index()
            .ToDictionary(pair => pair.Item, pair => pair.Index);

        stringToInt = vocab;
        intToString = vocab.ToDictionary(pair => pair.Value, pair => pair.Key);
    }

    public int[] Encode(string text)
    {
        var preprocessed = Preprocess(text);

        var ids = preprocessed.Select(s => stringToInt[s]).ToArray();
        return ids;
    }

    public string Decode(int[] ids)
    {
        var text = string.Join(' ', ids.Select(i => intToString[i]));

        text = SpacesBeforePunctuation.Replace(text, "${punctuation}");
        return text;
    }

    private static IEnumerable<string> Preprocess(string text) =>
        SpacesAndPunctuation
            .Split(text)
            .Select(item => item.Trim())
            .Where(item => item is not "");
}