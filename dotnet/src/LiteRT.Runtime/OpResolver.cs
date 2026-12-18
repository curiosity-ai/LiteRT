// Port of tflite/core/api/op_resolver.h and tflite/mutable_op_resolver.{h,cc}.
using LiteRT.Schema.Tflite;

namespace LiteRT.Runtime;

/// <summary>Port of <c>OpResolver</c>.</summary>
public interface IOpResolver
{
    TfLiteRegistration? FindOp(BuiltinOperator op, int version);
    TfLiteRegistration? FindOp(string customOp, int version);
}

/// <summary>Port of <c>MutableOpResolver</c>.</summary>
public class MutableOpResolver : IOpResolver
{
    private readonly Dictionary<(BuiltinOperator, int), TfLiteRegistration> _builtins = [];
    private readonly Dictionary<(string, int), TfLiteRegistration> _customs = [];

    public void AddBuiltin(BuiltinOperator op, TfLiteRegistration registration, int minVersion = 1, int maxVersion = 1)
    {
        for (int v = minVersion; v <= maxVersion; v++)
        {
            var r = registration.Clone();
            r.BuiltinCode = op;
            r.Version = v;
            _builtins[(op, v)] = r;
        }
    }

    public void AddCustom(string name, TfLiteRegistration registration, int minVersion = 1, int maxVersion = 1)
    {
        for (int v = minVersion; v <= maxVersion; v++)
        {
            var r = registration.Clone();
            r.BuiltinCode = BuiltinOperator.Custom;
            r.CustomName = name;
            r.Version = v;
            _customs[(name, v)] = r;
        }
    }

    public void AddAll(MutableOpResolver other)
    {
        foreach (var kv in other._builtins) _builtins[kv.Key] = kv.Value;
        foreach (var kv in other._customs) _customs[kv.Key] = kv.Value;
    }

    public virtual TfLiteRegistration? FindOp(BuiltinOperator op, int version) =>
        _builtins.TryGetValue((op, version), out var r) ? r : null;

    public virtual TfLiteRegistration? FindOp(string customOp, int version) =>
        _customs.TryGetValue((customOp, version), out var r) ? r : null;

    public IEnumerable<BuiltinOperator> RegisteredBuiltins => _builtins.Keys.Select(k => k.Item1).Distinct();
}
