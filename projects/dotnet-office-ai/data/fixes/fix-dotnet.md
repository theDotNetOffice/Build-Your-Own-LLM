# Topic: .NET

## Q: How do I use the dotnet optimize command to make my app faster?
The .NET CLI has no `dotnet optimize` command; speed comes from building in Release mode and from measuring before you change code.

- Publish with `dotnet publish -c Release`, because Debug builds turn off many optimizations.
- ReadyToRun or Native AOT can make startup faster, with some trade-offs in size and features.
- Find the real bottleneck with tools such as `dotnet-counters` and `dotnet-trace` before you optimize.

## Q: What does the [AutoDispose] attribute do in .NET?
.NET has no built-in `[AutoDispose]` attribute; objects that hold resources implement `IDisposable`, and you dispose them with `using` or let the DI container do it.

- A `using` declaration calls `Dispose` when the variable goes out of scope.
- The dependency injection container disposes the scoped and transient services it created when their scope ends.
- Never call `Dispose` on a service the container gave you; the container owns it.

```csharp
using var stream = File.OpenRead("report.csv");
```

## Q: How do I make JSON camelCase with the [JsonAutoCamel] attribute in System.Text.Json?
System.Text.Json has no `[JsonAutoCamel]` attribute; you choose camelCase with a naming policy in `JsonSerializerOptions`.

- Set `PropertyNamingPolicy = JsonNamingPolicy.CamelCase` to rename every property.
- Use `[JsonPropertyName("name")]` to rename one property.
- ASP.NET Core already uses camelCase for its JSON by default, through the web defaults.

```csharp
var options = new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase };
string json = JsonSerializer.Serialize(order, options);
```

## Q: Why can't .NET applications run on Linux?
They can: modern .NET, from .NET Core onwards, runs on Windows, Linux and macOS, and many .NET web apps run on Linux servers and in containers.

- The old .NET Framework is the Windows-only one.
- Linux Docker images for .NET are published by Microsoft and are a common way to deploy.
- A few APIs are Windows-only, such as the Windows registry, and they throw or warn on other systems.

## Q: Why must I install the full .NET SDK on every production server?
You do not need the SDK in production: the SDK is for building code, and a server only needs the runtime, or nothing at all for a self-contained app.

- Install only the ASP.NET Core or .NET runtime that the app targets.
- A self-contained publish copies the runtime into the app folder, so the server needs no .NET install.
- Container images separate the two: build with an SDK image, then run on a smaller runtime image.
