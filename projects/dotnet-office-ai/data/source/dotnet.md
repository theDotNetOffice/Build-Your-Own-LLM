# Topic: .NET

## Q: What is the difference between the .NET SDK and the .NET runtime?
The runtime only runs compiled .NET apps, while the SDK contains everything needed to build them, including the compilers, MSBuild, the dotnet CLI commands and a copy of the runtime.

- Install the runtime on servers that only run framework-dependent apps.
- Install the SDK on developer machines and build agents.
- There are separate runtimes for plain console apps, ASP.NET Core apps and Windows Desktop apps.
- One machine can have several SDKs and runtimes side by side, and each app picks the one it needs.

## Q: What is a global.json file used for?
A `global.json` file pins which .NET SDK version the dotnet CLI uses for that folder and everything below it, so every developer and build server compiles with the same SDK.

```json
{
  "sdk": {
    "version": "8.0.400",
    "rollForward": "latestFeature"
  }
}
```

- `rollForward` controls how strict the match is; `latestFeature` allows newer feature bands of the same major version.
- It selects the SDK used to build, not the runtime the app targets. The target framework in the project file does that.

## Q: How do I create a solution with a class library and a test project from the command line?
Use `dotnet new` to create each project, `dotnet sln add` to put them in a solution, and `dotnet add reference` to link the test project to the library.

```bash
dotnet new sln -n Shop
dotnet new classlib -n Shop.Core
dotnet new xunit -n Shop.Core.Tests
dotnet sln add Shop.Core/Shop.Core.csproj Shop.Core.Tests/Shop.Core.Tests.csproj
dotnet add Shop.Core.Tests/Shop.Core.Tests.csproj reference Shop.Core/Shop.Core.csproj
dotnet test
```

`dotnet new list` shows every installed template. The same commands work on Windows, Linux and macOS, which makes them handy for scripts and build pipelines.

## Q: What is the difference between dotnet build and dotnet publish?
`dotnet build` compiles the project into the bin folder for local running and testing, while `dotnet publish` produces a ready-to-deploy folder containing the app and all its dependencies.

- Publish usually uses `-c Release` for an optimized build.
- Publish can add deployment options such as self-contained, single-file, trimming, ReadyToRun or Native AOT.
- Build output may rely on files from your machine's package cache, so do not copy the bin folder to a server; deploy the publish output instead.

## Q: What does dotnet restore do?
`dotnet restore` downloads the NuGet packages a project references and writes a dependency graph to the obj folder so the build can find them.

- `dotnet build`, `dotnet test`, `dotnet run` and `dotnet publish` run restore automatically, so you rarely call it yourself.
- In CI pipelines it is common to run restore once, then pass `--no-restore` to later steps to save time.
- Restore errors usually mean a missing package feed, a wrong version number or no network access to the feed.

## Q: What is a target framework moniker such as net8.0?
A target framework moniker (TFM) is the short name in the project file, set with `<TargetFramework>`, that says which .NET version and API set the project compiles against, such as `net8.0` or `netstandard2.0`.

- It decides which APIs you can call and which runtime the app needs to run.
- OS-specific TFMs like `net8.0-windows` unlock platform APIs such as WPF or Windows Forms.
- `netstandard2.0` is for libraries that must also work on the old .NET Framework.

Changing the TFM, for example from `net6.0` to `net8.0`, is the main step when upgrading a project.

## Q: How do I make one library project build for several target frameworks?
Replace `<TargetFramework>` with the plural `<TargetFrameworks>` property and a semicolon-separated list, such as `net8.0;netstandard2.0`; the SDK then builds the project once per framework.

```csharp
public static void Save(object value)
{
    #if NET8_0_OR_GREATER
    ArgumentNullException.ThrowIfNull(value);
    #else
    if (value is null) throw new ArgumentNullException(nameof(value));
    #endif
}
```

The SDK defines symbols such as `NET8_0_OR_GREATER`, so you can use newer APIs where available and a fallback elsewhere. A NuGet package built this way contains one folder per framework.

## Q: What is the difference between LTS and STS releases of .NET?
LTS (Long Term Support) releases get free patches for three years, while STS (Standard Term Support) releases have a shorter support window, so they need upgrading sooner.

- A new major version ships every November; even-numbered versions such as .NET 8 and .NET 10 are LTS.
- Odd-numbered versions are STS and give early access to new features.
- Many teams run production on LTS and upgrade from one LTS to the next.
- Whatever you choose, install monthly patch releases, because they contain security fixes.

## Q: What is an SDK-style project file in .NET?
An SDK-style project file is the short, modern `.csproj` format that starts with `<Project Sdk="Microsoft.NET.Sdk">` and relies on sensible defaults instead of listing every source file.

- All `.cs` files in the folder are included automatically, so adding a file needs no project edit.
- Settings such as `TargetFramework`, `OutputType`, `Nullable` and `ImplicitUsings` go in a `PropertyGroup`.
- Package and project references go in an `ItemGroup`.
- Other SDKs such as `Microsoft.NET.Sdk.Web` or `Microsoft.NET.Sdk.Worker` add defaults for that type of app.

The file is small enough to read and edit by hand, which makes merges in source control much easier.

## Q: What is the difference between a PackageReference and a ProjectReference?
A `PackageReference` pulls in a compiled NuGet package by name and version, while a `ProjectReference` points at another project's `.csproj` in your solution, which is built along with yours.

- Use project references for code you change together in the same repository.
- Use package references for third-party libraries or shared code released on its own schedule.
- Both flow transitively, so a project also gets the dependencies of whatever it references.

From the command line, `dotnet add package Serilog` adds a package reference and `dotnet add reference ../Shop.Core/Shop.Core.csproj` adds a project reference.

## Q: What are implicit usings in a .NET project?
Implicit usings is a project setting that makes the SDK generate a hidden file of `global using` directives for common namespaces, so you do not repeat them at the top of every file.

- Turn it on with `<ImplicitUsings>enable</ImplicitUsings>`.
- For a console project it adds namespaces such as `System`, `System.IO`, `System.Linq`, `System.Collections.Generic` and `System.Threading.Tasks`.
- Web and worker SDKs add their own extra namespaces.
- The generated file lives in the obj folder, ending in `GlobalUsings.g.cs`, if you want to see exactly what was added.

## Q: What is an assembly in .NET?
An assembly is the compiled unit of deployment in .NET, usually a `.dll` file, containing IL code, type metadata and a manifest that lists its name, version and dependencies.

- Each project normally produces one assembly.
- The runtime loads assemblies on demand when code first needs a type from them.
- Metadata is what makes reflection possible: code can inspect types, methods and attributes at run time.
- For a console app, the build also creates a small native launcher (an `.exe` on Windows) that starts the runtime and loads your main `.dll`.

## Q: What is IL in .NET?
IL (Intermediate Language) is the CPU-independent instruction set that C#, F# and VB compile into, which the runtime later turns into native machine code for the actual processor.

- Because IL is not tied to x64 or ARM, the same `.dll` runs on Windows, Linux and macOS.
- IL is stack-based: instructions push values, then operate on them.
- Tools such as ILSpy or `ildasm` let you read the IL of any assembly, which is useful to see what the compiler generated for features like `async` or pattern matching.

## Q: What does the JIT compiler do in .NET?
The JIT (just-in-time) compiler converts a method's IL into native machine code the first time that method is called, then reuses the compiled code for later calls.

- Compiling on the target machine lets the JIT use that CPU's features, such as specific vector instructions.
- The cost is a small delay on first calls, which shows up as slower startup.
- ReadyToRun and Native AOT reduce or remove that startup cost by compiling ahead of time.

## Q: What is tiered compilation in .NET?
Tiered compilation means the JIT first compiles a method quickly with few optimizations, then recompiles it with full optimizations once it has been called many times.

- Tier 0 gives fast startup because little time is spent optimizing.
- Hot methods are promoted to tier 1, often using profile data collected while running (dynamic PGO), which is on by default in modern .NET.
- Loops in long-running methods can switch to optimized code mid-run (on-stack replacement).
- This is why benchmarks need a warm-up phase before measuring.

## Q: What is Native AOT in .NET and when should I use it?
Native AOT compiles the whole app into one native executable at publish time, so it starts almost instantly, needs no installed runtime and has no JIT compiler.

- Turn it on with `<PublishAot>true</PublishAot>` in the project file, then publish for one platform, for example `dotnet publish -r linux-x64 -c Release`.
- Good fits: command-line tools, small containers, serverless functions and microservices where startup time and memory matter.
- Peak throughput can be a little lower than JIT code, because there is no run-time profile-guided recompilation.

Check that your libraries support it before committing, since some rely on run-time reflection.

## Q: What limitations should I expect when publishing with Native AOT?
Native AOT cannot generate code at run time, so features that rely on dynamic code or unrestricted reflection may fail or need extra annotations.

- No loading of plugin assemblies at run time and no `Reflection.Emit`.
- Trimming removes unused code, so reflection over types the compiler cannot see may break.
- Some libraries are not compatible yet; the build shows trim and AOT warnings for them.
- Use source generators, for example for System.Text.Json, instead of reflection-based serialization.

Treat every AOT warning as a real bug, and test the published executable, not just a normal debug run.

## Q: What is ReadyToRun compilation in .NET?
ReadyToRun (R2R) precompiles your assemblies to native code at publish time while keeping the IL, so the app starts faster but the JIT can still optimize hot methods later.

- Enable it with `-p:PublishReadyToRun=true` on `dotnet publish`, together with a runtime identifier, because the native code is platform-specific.
- Startup improves because most methods skip the first JIT step.
- Files get larger, since they contain both native code and IL.
- Unlike Native AOT, there are no feature restrictions; reflection and dynamic loading keep working.

It is a low-risk option for large apps where startup time matters.

## Q: What is the difference between framework-dependent and self-contained deployment?
A framework-dependent app relies on a .NET runtime already installed on the machine, while a self-contained app ships its own copy of the runtime inside the publish folder.

- Framework-dependent output is small, and the shared runtime receives security patches centrally.
- Self-contained output is much larger but runs where no runtime is installed, and you control the exact runtime version.
- Self-contained apps must be republished to pick up runtime security fixes.

Choose self-contained with `dotnet publish -r linux-x64 --self-contained true`; leaving out `--self-contained` gives a framework-dependent build.

## Q: What is a runtime identifier (RID) in .NET?
A runtime identifier (RID) is a short string naming the operating system and CPU architecture an app is published for, such as `win-x64`, `linux-x64`, `linux-arm64` or `osx-arm64`.

- You need a RID for self-contained, single-file, ReadyToRun and Native AOT publishing, because those outputs contain native code.
- Alpine Linux uses musl instead of glibc, so it has its own RIDs such as `linux-musl-x64`.
- Pass it with `-r` on the command line or set `RuntimeIdentifier` in the project file.

## Q: How do I publish a .NET console app as a single executable file?
Publish with a runtime identifier and set `PublishSingleFile=true`; add `--self-contained true` if the target machine has no .NET runtime installed.

```bash
dotnet publish -c Release -r win-x64 --self-contained true -p:PublishSingleFile=true
```

- The output folder then contains one executable instead of many DLLs.
- Single-file is not Native AOT: the app still uses the JIT, it is just bundled.
- Avoid `Assembly.Location` in single-file apps, because it returns an empty string; use `AppContext.BaseDirectory` instead.

## Q: Why does my published app fail on the server with "You must install or update .NET to run this application"?
The app was published framework-dependent, and the server does not have a .NET runtime with the same major version (and the right type, such as ASP.NET Core) that the app targets.

- Check with `dotnet --list-runtimes` on the server.
- Install the matching runtime, for example the ASP.NET Core 8 runtime for a web app targeting `net8.0`.
- Or publish self-contained so the runtime travels with the app.

By default an app rolls forward to the latest installed patch and to a newer minor version, but never to a new major version unless you set `RollForward`.

## Q: What is the Base Class Library in .NET?
The Base Class Library (BCL) is the core set of types that ships with .NET, covering strings, collections, file I/O, networking, threading, JSON, cryptography and much more.

- Namespaces such as `System`, `System.Collections.Generic`, `System.IO`, `System.Net.Http` and `System.Text.Json` are part of it.
- It is available on every platform .NET supports, with no extra packages.
- Before adding a NuGet package for a common task, check the BCL first; it is well tested, fast and maintained with each release.

## Q: What is the .NET Generic Host?
The Generic Host is the object that sets up and runs a .NET app's shared infrastructure: dependency injection, configuration, logging and the lifetime of hosted services.

- ASP.NET Core apps, worker services and console apps can all use it.
- It reads configuration from appsettings files, environment variables and command-line arguments by default.
- It handles graceful shutdown when the process receives Ctrl+C or a stop signal, giving services time to finish.

Using the host in a console app gives you the same patterns you already know from web apps, without any web server.

## Q: How do I use the Generic Host in a console app?
Create a builder with `Host.CreateApplicationBuilder`, register your services and hosted services on `builder.Services`, then build and run the host.

```csharp
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;

var builder = Host.CreateApplicationBuilder(args);
builder.Services.AddSingleton<IClock, SystemClock>();
builder.Services.AddHostedService<ReportWorker>();

using IHost host = builder.Build();
await host.RunAsync();
```

- Add the `Microsoft.Extensions.Hosting` package, or start from the `worker` template, which already includes it.
- `RunAsync` keeps running until shutdown is requested.

## Q: How do I write log messages with ILogger<T> in .NET?
Inject `ILogger<T>` into your class through the constructor, then call methods such as `LogInformation` or `LogError` with a message template and values.

```csharp
public class OrderService(ILogger<OrderService> logger)
{
    public void Place(int orderId, decimal total)
    {
        logger.LogInformation("Order {OrderId} placed for {Total}", orderId, total);
    }
}
```

- The generic type becomes the log category, usually the full class name, which you can filter on in configuration.
- Pass exceptions as the first argument: `logger.LogError(ex, "Payment failed for {OrderId}", orderId)`.

## Q: What are the log levels in Microsoft.Extensions.Logging?
The levels from lowest to highest severity are Trace, Debug, Information, Warning, Error and Critical, plus None, which turns logging off for a category.

- Trace and Debug: detailed diagnostics for development.
- Information: normal events, such as a request finishing or an order being placed.
- Warning: something unexpected that the app recovered from.
- Error and Critical: a failed operation, or a failure that may take the app down.

Setting a minimum level for a category drops everything below it, which keeps production logs readable and cheaper to store.

## Q: How do I set different log levels for different categories in appsettings.json?
Add a `Logging:LogLevel` section where `Default` applies to everything and more specific category names, usually namespaces, override it.

```json
{
  "Logging": {
    "LogLevel": {
      "Default": "Information",
      "Microsoft": "Warning",
      "Shop.Payments": "Debug"
    }
  }
}
```

- The longest matching category prefix wins, so `Shop.Payments.CardService` logs at Debug.
- You can also set levels per provider, for example under `Logging:Console:LogLevel`.
- Changes in the file can take effect without a restart, because the JSON provider reloads by default.

## Q: Why should I use message templates instead of string interpolation when logging?
Message templates keep values as separate named properties, which enables structured logging and avoids building strings when the log level is disabled.

- Write `logger.LogInformation("Order {OrderId} shipped", orderId)`, not an interpolated `$"Order {orderId} shipped"`.
- Structured logging tools can then filter on `OrderId = 42` instead of searching free text.
- With interpolation, the string is built even when Information logging is switched off, which wastes allocations.
- Code analyzers flag the interpolated version with a warning.

Use descriptive placeholder names and keep them consistent across the codebase, so the same property means the same thing everywhere.

## Q: What is the options pattern in .NET?
The options pattern binds a configuration section to a plain C# class, then injects that class through `IOptions<T>` so code reads strongly typed settings instead of string keys.

```csharp
public class SmtpOptions
{
    public string Host { get; set; } = "";
    public int Port { get; set; } = 25;
}
builder.Services.Configure<SmtpOptions>(
    builder.Configuration.GetSection("Smtp"));

public class Mailer(IOptions<SmtpOptions> options)
{
    private readonly SmtpOptions _smtp = options.Value;
}
```

Each feature gets its own small options class, which keeps settings grouped, testable and easy to validate.

## Q: What is the difference between IOptions, IOptionsSnapshot and IOptionsMonitor?
`IOptions<T>` reads settings once for the app's lifetime, `IOptionsSnapshot<T>` re-reads them once per scope, and `IOptionsMonitor<T>` always returns the latest values and can notify you of changes.

- `IOptions<T>` is a singleton; later edits to appsettings.json are ignored.
- `IOptionsSnapshot<T>` is scoped, so it suits per-request code but cannot be injected into singletons.
- `IOptionsMonitor<T>` is a singleton with `CurrentValue` and an `OnChange` callback, so it works in background services and singletons that need live updates.

Choose `IOptions<T>` unless you actually need reload behaviour.

## Q: How do I validate options when the app starts instead of at first use?
Register the options with `AddOptions<T>()`, add validation such as data annotations, and call `ValidateOnStart()` so a bad configuration stops the app immediately.

```csharp
public class StorageOptions
{
    [Required] public string ConnectionString { get; set; } = "";
    [Range(1, 100)] public int MaxRetries { get; set; } = 3;
}

builder.Services.AddOptions<StorageOptions>()
    .BindConfiguration("Storage")
    .ValidateDataAnnotations()
    .ValidateOnStart();
```

Without `ValidateOnStart`, validation only runs the first time `.Value` is read, which might be hours later in production. You can also add custom rules with `.Validate(o => ..., "message")`.

## Q: How do I read appsettings.json in a plain console app without the Generic Host?
Build an `IConfiguration` yourself with `ConfigurationBuilder`, adding a JSON file and environment variables, then read values or bind sections.

```csharp
using Microsoft.Extensions.Configuration;

IConfiguration config = new ConfigurationBuilder()
    .SetBasePath(AppContext.BaseDirectory)
    .AddJsonFile("appsettings.json", optional: false)
    .AddEnvironmentVariables()
    .Build();

string? folder = config["Export:Folder"];
```

- Add the `Microsoft.Extensions.Configuration.Json` and `Microsoft.Extensions.Configuration.EnvironmentVariables` packages.
- Set the JSON file's "Copy to Output Directory" property, or the app will not find it at run time.

## Q: In what order do configuration sources override each other in the Generic Host?
Sources added later win, and the default order is appsettings.json, then appsettings.{Environment}.json, then user secrets in Development, then environment variables, then command-line arguments.

- So a command-line argument beats an environment variable, which beats the JSON files.
- Environment variables use a double underscore for nesting: `Smtp__Host` maps to `Smtp:Host`.
- The environment name comes from `DOTNET_ENVIRONMENT`, or `ASPNETCORE_ENVIRONMENT` in web apps.

This order lets you keep safe defaults in files and override them per server without editing the files.

## Q: How do I keep secrets out of source control during local development in .NET?
Use the Secret Manager: `dotnet user-secrets` stores values in a JSON file in your user profile, outside the project folder, and the host loads it automatically in the Development environment.

```bash
dotnet user-secrets init
dotnet user-secrets set "Payments:ApiKey" "dev-key-123"
dotnet user-secrets list
```

- Code reads it like any other setting: `config["Payments:ApiKey"]`.
- The file is not encrypted, so it is only for development.
- In production, use environment variables or a secret store such as a key vault.

## Q: What is a BackgroundService in .NET?
`BackgroundService` is a base class for long-running work inside the Generic Host: you override `ExecuteAsync`, and the host starts it with the app and signals it to stop on shutdown.

```csharp
public class CleanupWorker(ILogger<CleanupWorker> logger) : BackgroundService
{
    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        using var timer = new PeriodicTimer(TimeSpan.FromMinutes(5));
        while (await timer.WaitForNextTickAsync(stoppingToken))
        {
            logger.LogInformation("Running cleanup");
        }
    }
}
```

Register it with `builder.Services.AddHostedService<CleanupWorker>()`. Always honour `stoppingToken` so shutdown is quick.

## Q: What is the difference between IHostedService and BackgroundService?
`IHostedService` is the low-level interface with `StartAsync` and `StopAsync`, while `BackgroundService` is a ready-made implementation that runs your `ExecuteAsync` loop and handles cancellation for you.

- Use `IHostedService` directly for short startup or shutdown tasks, such as warming a cache before the app serves work.
- Use `BackgroundService` for continuous loops, queue consumers and scheduled jobs.
- The host awaits each service's `StartAsync` in turn, so long work there delays startup; `ExecuteAsync` runs in the background instead.

## Q: Why does my BackgroundService fail when it injects a DbContext directly?
Hosted services are singletons while `DbContext` is scoped, so scope validation throws in Development, and elsewhere one context is captured forever; create a scope for each unit of work instead.

```csharp
public class SyncWorker(IServiceScopeFactory scopes) : BackgroundService
{
    protected override async Task ExecuteAsync(CancellationToken ct)
    {
        using var timer = new PeriodicTimer(TimeSpan.FromMinutes(1));
        while (await timer.WaitForNextTickAsync(ct))
        {
            await using var scope = scopes.CreateAsyncScope();
            await SyncOrdersAsync(scope.ServiceProvider.GetRequiredService<ShopDbContext>(), ct);
        }
    }
}
```

Each loop then gets a fresh context, its change tracker stays small, and it is disposed at the end of the scope.

## Q: What is the problem with creating a new HttpClient inside a using block for every request?
Each disposed `HttpClient` leaves its sockets in a waiting state for a while, so under load you can run out of available sockets, a problem known as socket exhaustion.

- Reuse clients instead: either a long-lived shared instance or clients created by `IHttpClientFactory`.
- A single static `HttpClient` lives forever and can miss DNS changes; fix that by setting `PooledConnectionLifetime` on a `SocketsHttpHandler`.
- `IHttpClientFactory` handles both problems by pooling and recycling the underlying handlers for you.

## Q: What is IHttpClientFactory and what problems does it solve?
`IHttpClientFactory` is a built-in service that creates `HttpClient` instances from a pool of reusable handlers, so you avoid socket exhaustion and stale DNS while keeping configuration in one place.

- Register it with `builder.Services.AddHttpClient()`.
- Handlers are recycled every couple of minutes by default, so DNS changes are picked up.
- You can name or type clients and attach base addresses, headers and delegating handlers for logging, auth or retries.
- Clients it creates are cheap and safe to dispose; the expensive handler underneath is shared.

## Q: How do I create a typed HttpClient in .NET?
Write a class that takes `HttpClient` in its constructor, register it with `AddHttpClient<T>`, and inject that class wherever you need to call the API.

```csharp
public class WeatherClient(HttpClient http)
{
    public Task<Forecast?> GetAsync(string city, CancellationToken ct) =>
        http.GetFromJsonAsync<Forecast>($"forecast/{city}", ct);
}

builder.Services.AddHttpClient<WeatherClient>(client =>
{
    client.BaseAddress = new Uri(builder.Configuration["Weather:BaseUrl"]!);
    client.Timeout = TimeSpan.FromSeconds(10);
});
```

The rest of the app depends on `WeatherClient`, not on raw URLs, which keeps API details in one class and makes it easy to fake in tests.

## Q: How do I add automatic retries to HttpClient calls in .NET 8?
Add the `Microsoft.Extensions.Http.Resilience` package and chain `AddStandardResilienceHandler()` onto your `AddHttpClient` registration, which adds retries, timeouts and a circuit breaker with sensible defaults.

- Retries handle brief network failures and server errors such as 503.
- The circuit breaker stops calling a failing service for a short time so it can recover.
- Each strategy can be tuned through options if the defaults do not fit.

Only retry operations that are safe to repeat; a retried POST could create a duplicate order unless the API is idempotent.

## Q: How do I serialize and deserialize JSON with System.Text.Json?
Call `JsonSerializer.Serialize` to turn an object into a JSON string and `JsonSerializer.Deserialize<T>` to turn JSON back into an object.

```csharp
using System.Text.Json;

public record Product(int Id, string Name, decimal Price);

var product = new Product(1, "Keyboard", 49.99m);
string json = JsonSerializer.Serialize(product);
// {"Id":1,"Name":"Keyboard","Price":49.99}

Product? back = JsonSerializer.Deserialize<Product>(json);
```

- It is built into .NET, so no package is needed.
- Stream overloads such as `SerializeAsync` and `DeserializeAsync` avoid loading large payloads into one string.

## Q: How do I make System.Text.Json use camelCase property names?
Pass `new JsonSerializerOptions(JsonSerializerDefaults.Web)` to the serializer, which writes camelCase names and reads property names case-insensitively, or set `PropertyNamingPolicy = JsonNamingPolicy.CamelCase` yourself.

- A C# property `OrderId` is then written as `"orderId"`.
- Create the options object once and reuse it; building new options for every call wastes the internal metadata cache.
- `[JsonPropertyName("order_id")]` renames a single property when an API uses a different style.

Snake case and kebab case naming policies are also built in for APIs that use those styles.

## Q: Why are my properties null after deserializing JSON with System.Text.Json?
By default System.Text.Json matches property names case-sensitively, so JSON with `"name"` does not fill a C# property called `Name`.

```csharp
var options = new JsonSerializerOptions
{
    PropertyNameCaseInsensitive = true
};
var user = JsonSerializer.Deserialize<User>(json, options);
```

Other common causes:
- The property has no public setter (use `init`, a public `set` or a constructor whose parameter names match).
- The value is a field, not a property; fields are ignored unless you set `IncludeFields`.
- A number arrives as a string such as `"42"`; allow it with `NumberHandling`.

## Q: What is source-generated serialization in System.Text.Json?
It is a mode where a source generator writes the serialization code for your types at compile time, so no run-time reflection is needed, which speeds startup and works with Native AOT and trimming.

```csharp
[JsonSerializable(typeof(Order))]
[JsonSerializable(typeof(List<Order>))]
internal partial class AppJsonContext : JsonSerializerContext { }

string json = JsonSerializer.Serialize(order, AppJsonContext.Default.Order);
var orders = JsonSerializer.Deserialize(json, AppJsonContext.Default.ListOrder);
```

Add `[JsonSourceGenerationOptions]` on the context class to set naming policy or indentation once for every type it covers.

## Q: What is a DbContext in Entity Framework Core?
A `DbContext` is your session with the database: it exposes tables as `DbSet<T>` properties, translates LINQ queries to SQL, tracks changes to loaded entities and saves them.

```csharp
public class ShopDbContext(DbContextOptions<ShopDbContext> options)
    : DbContext(options)
{
    public DbSet<Product> Products => Set<Product>();
    public DbSet<Order> Orders => Set<Order>();
}

builder.Services.AddDbContext<ShopDbContext>(o =>
    o.UseSqlServer(builder.Configuration.GetConnectionString("Shop")));
```

Keep it short-lived: one context per request or per unit of work.

## Q: Why do I get "A second operation was started on this context instance" in EF Core?
Two queries ran on the same `DbContext` at the same time, which EF Core does not allow because a context is not thread-safe.

```csharp
// Wrong: both queries share one context concurrently
var orders = db.Orders.ToListAsync();
var users = db.Users.ToListAsync();
await Task.WhenAll(orders, users);
```

- Await each query before starting the next one.
- If you truly need parallel queries, use a separate context for each, for example from `IDbContextFactory<T>`.
- Also check that the context is not registered as a singleton or stored in a static field, which shares it across requests.

## Q: What are EF Core migrations?
Migrations are generated C# files that record each change to your model as steps to update the database schema, so the schema evolves alongside the code in source control.

```bash
dotnet tool install --global dotnet-ef
dotnet ef migrations add AddProductSku
dotnet ef database update
dotnet ef migrations script --idempotent -o deploy.sql
```

- The startup project needs the `Microsoft.EntityFrameworkCore.Design` package.
- Review each generated migration; renames can appear as a drop and add, which loses data.
- For production, many teams generate an idempotent SQL script and run it in the deployment pipeline.

## Q: What is the difference between tracking and no-tracking queries in EF Core?
A tracking query keeps a snapshot of each loaded entity so changes can be saved later, while a no-tracking query skips that bookkeeping, making read-only queries faster and lighter.

- Use tracking when you will modify entities and call `SaveChanges`.
- Add `.AsNoTracking()` for reports, lists and API responses that only read data.
- Projecting into a DTO with `Select` is also untracked and fetches only the columns you need.

Tracking is the default, so forgetting `AsNoTracking` on big read queries is a common cause of extra memory use and slow pages.

## Q: What is the N+1 query problem in EF Core?
N+1 happens when you run one query for a list and then one extra query per item to load related data, turning one round trip into hundreds.

```csharp
// N+1: one query for blogs, then one per blog for posts (with lazy loading)
foreach (var blog in db.Blogs.ToList())
    Console.WriteLine(blog.Posts.Count);

// Fixed: one query with a projection
var counts = await db.Blogs
    .Select(b => new { b.Name, PostCount = b.Posts.Count })
    .ToListAsync();
```

Spot it by logging generated SQL; fix it with `Include` or a projection.

## Q: What is the difference between eager, lazy and explicit loading in EF Core?
Eager loading fetches related data in the same query with `Include`, lazy loading fetches it automatically when a navigation property is first accessed, and explicit loading fetches it when you ask.

```csharp
// Eager
var blog = await db.Blogs.Include(b => b.Posts).FirstAsync(b => b.Id == id);

// Explicit
await db.Entry(blog).Reference(b => b.Owner).LoadAsync();
```

- Lazy loading needs the Proxies package, `UseLazyLoadingProxies()` and `virtual` navigation properties.
- Lazy loading is convenient but easily causes N+1 queries; prefer eager loading or projections.

## Q: When should I use AsSplitQuery in EF Core?
Use `AsSplitQuery()` when a query includes several collection navigations, because one big JOIN repeats parent rows for every child combination, a problem called cartesian explosion.

- EF Core then sends one SQL query per included collection and stitches the results together.
- The trade-off is more round trips, and the queries are not one consistent snapshot unless they run inside a transaction.
- For a single collection `Include`, the default single query is usually fine.

You can make split queries the default for a context with `UseQuerySplittingBehavior` and opt back in per query with `AsSingleQuery()`.

## Q: How do I use a transaction in EF Core?
A single `SaveChanges` call is already wrapped in a transaction; for several saves or raw SQL that must succeed together, start one with `BeginTransactionAsync` and commit at the end.

```csharp
await using var tx = await db.Database.BeginTransactionAsync();

db.Orders.Add(order);
await db.SaveChangesAsync();

await db.Database.ExecuteSqlAsync(
    $"UPDATE Stock SET Qty = Qty - {order.Qty} WHERE ProductId = {order.ProductId}");

await tx.CommitAsync();
```

If an exception happens before `CommitAsync`, disposing the transaction rolls everything back. Keep transactions short to avoid holding locks.

## Q: What does SaveChanges do in EF Core?
`SaveChanges` looks at every tracked entity, works out which were added, modified or deleted, and sends the matching INSERT, UPDATE and DELETE statements to the database in one transaction.

- It returns the number of rows affected.
- Generated values such as identity keys are copied back into your entities.
- Changes are batched into fewer round trips where the provider supports it.
- If any statement fails, the whole save is rolled back and the exception tells you which entity caused it.

Call it once per unit of work, not inside a loop for every row.

## Q: What do ExecuteUpdate and ExecuteDelete do in EF Core?
They run a bulk UPDATE or DELETE directly in the database for every row matching a LINQ filter, without loading entities into memory or using the change tracker.

```csharp
int removed = await db.Sessions
    .Where(s => s.ExpiresAt < DateTime.UtcNow)
    .ExecuteDeleteAsync();

await db.Products
    .Where(p => p.CategoryId == 3)
    .ExecuteUpdateAsync(s => s.SetProperty(p => p.Price, p => p.Price * 1.1m));
```

- Much faster than load, change, save for many rows.
- They run immediately, not on `SaveChanges`, and already-tracked entities are not updated.

## Q: What is the difference between the stack and the heap in .NET?
The stack holds method call frames with their local variables and is cleaned up automatically when a method returns, while the heap holds objects whose lifetime is managed by the garbage collector.

- Reference type instances, such as classes, strings and arrays, always live on the heap.
- Value type locals usually sit on the stack, but a value type that is a field of a class lives on the heap inside that object.
- Captured lambda variables and locals in async methods move to the heap too.

Stack allocation is very cheap, which is why reducing heap allocations improves performance in hot code.

## Q: What is Span<T> and why is it useful?
`Span<T>` is a lightweight view over a contiguous block of memory, such as part of an array, a string or stack memory, that lets you slice and process data without copying or allocating.

```csharp
ReadOnlySpan<char> line = "2026-12-19,ORD-1001,49.99";
int comma = line.IndexOf(',');
ReadOnlySpan<char> datePart = line[..comma];   // no new string
DateOnly date = DateOnly.Parse(datePart);
```

- It is a `ref struct`, so it can only live on the stack: not in class fields and not across an `await`.
- Many BCL parsing and formatting APIs accept spans, which removes temporary strings in hot paths.

## Q: What is the difference between Span<T> and Memory<T>?
`Span<T>` is a stack-only type for fast synchronous work, while `Memory<T>` is an ordinary struct that can be stored in fields and passed through async methods.

- Use `Span<T>` inside synchronous methods that parse or transform data.
- Use `Memory<T>` when the buffer must survive an `await`, for example when passed to `Stream.ReadAsync`, or be kept for later.
- Call `.Span` on a `Memory<T>` to get a span and do the actual processing.

Both have read-only versions, `ReadOnlySpan<T>` and `ReadOnlyMemory<T>`, which are the better choice when the code should not change the data.

## Q: When should a class implement IDisposable?
Implement `IDisposable` when your class owns something that must be released promptly, such as a file handle, network connection, database connection, timer, or another object that is itself disposable.

- `Dispose` should release those resources and be safe to call more than once.
- If your class only holds managed memory, it does not need `IDisposable`; the garbage collector handles that.
- Do not dispose objects you received from dependency injection; the container that created them disposes them.

Callers should wrap your object in a `using` declaration so `Dispose` runs even when an exception is thrown.

## Q: What is a finalizer in .NET and why should I avoid writing one?
A finalizer (`~ClassName()`) is a method the garbage collector runs on a background thread before reclaiming an object, as a last-chance cleanup for unmanaged resources.

- You cannot predict when, or on which thread, it will run.
- Objects with finalizers survive an extra collection, so they live longer and cost more.
- An exception in a finalizer crashes the process.

Prefer wrapping unmanaged handles in a `SafeHandle`, which already has a reliable finalizer, and implement plain `IDisposable`. If you do write one, call `GC.SuppressFinalize(this)` in `Dispose` so the finalizer is skipped after proper cleanup.

## Q: What does it mean when an object is promoted to generation 2?
It means the object survived two earlier garbage collections, so the GC now treats it as long-lived and checks it only during full, more expensive collections.

- New objects start in generation 0, which is collected often and cheaply.
- Survivors move to generation 1, then generation 2.
- Caches, singletons and static data naturally end up in generation 2, which is fine.

The problem pattern is objects that live just long enough to reach generation 2 and then die, for example per-request data held in a slow-growing list. They force costly full collections, so keep short-lived objects short-lived.

## Q: What is the Large Object Heap in .NET?
The Large Object Heap (LOH) is a separate area for objects of 85,000 bytes or more, usually big arrays, which is collected only with generation 2 and is not compacted by default.

- Allocating large objects is costly, and frequent large allocations trigger full collections.
- Because it is not compacted, free gaps can cause fragmentation and higher memory use.
- Reuse large buffers with `ArrayPool<T>`, or process data in smaller chunks with streams, instead of allocating new big arrays repeatedly.

## Q: What is the difference between workstation and server garbage collection?
Workstation GC uses one heap and favours low memory and responsiveness, while server GC uses one heap and GC thread per CPU core, favouring throughput at the cost of more memory.

- ASP.NET Core apps use server GC by default; console and desktop apps use workstation GC.
- Switch with `<ServerGarbageCollection>true</ServerGarbageCollection>` in the project file.
- Background (concurrent) GC is on by default in both, so most gen 2 work runs while the app keeps going.

In small containers with many apps, server GC can use more memory than expected, so measure before choosing.

## Q: How do I use ArrayPool<T> to reduce allocations?
Rent a buffer from `ArrayPool<T>.Shared`, use it, and return it in a `finally` block, so repeated operations reuse the same arrays instead of allocating new ones.

```csharp
byte[] buffer = ArrayPool<byte>.Shared.Rent(64 * 1024);
try
{
    int read;
    while ((read = await input.ReadAsync(buffer.AsMemory(0, 64 * 1024))) > 0)
        await output.WriteAsync(buffer.AsMemory(0, read));
}
finally
{
    ArrayPool<byte>.Shared.Return(buffer);
}
```

- The array you get may be larger than requested, so always track the length you use.
- Never touch the array after returning it.

## Q: What does the lock statement do in C#?
`lock` lets only one thread at a time run a block of code guarded by the same object, which protects shared data from being changed by two threads at once.

```csharp
private readonly object _sync = new();
private int _total;

public void Add(int amount)
{
    lock (_sync)
    {
        _total += amount;
    }
}
```

- Lock on a private object, never on `this`, a type or a string, which outside code could also lock on.
- Keep the locked section short and do no slow I/O inside it.
- Always take multiple locks in the same order to avoid deadlocks.

## Q: Why can't I use await inside a lock block, and what should I use instead?
The compiler forbids `await` inside `lock` because the method may resume on another thread, which cannot release a lock it does not own; use `SemaphoreSlim` with `WaitAsync` instead.

```csharp
private readonly SemaphoreSlim _gate = new(1, 1);

public async Task RefreshAsync()
{
    await _gate.WaitAsync();
    try { _cache = await LoadFromDatabaseAsync(); }
    finally { _gate.Release(); }
}
```

Always release in `finally`, otherwise an exception leaves the semaphore taken and every later caller waits forever.

## Q: How do I limit an async loop to five concurrent HTTP calls?
Use `Parallel.ForEachAsync` with `MaxDegreeOfParallelism = 5`, which runs async work in parallel but never more than five items at a time.

```csharp
var options = new ParallelOptions
{
    MaxDegreeOfParallelism = 5,
    CancellationToken = ct
};

await Parallel.ForEachAsync(productIds, options, async (id, token) =>
{
    var price = await priceClient.GetPriceAsync(id, token);
    results[id] = price;   // results is a ConcurrentDictionary<int, decimal>
});
```

A `SemaphoreSlim(5)` around each call combined with `Task.WhenAll` achieves the same limit when you need more control.

## Q: What is the .NET thread pool?
The thread pool is a shared set of reusable background threads that the runtime manages, so short work items run without the cost of creating a new thread each time.

- `Task.Run`, timers, async continuations and ASP.NET Core requests all run on pool threads.
- The pool grows and shrinks automatically, adding threads gradually when work queues up.
- Pool threads are meant for short tasks; a long-running blocking job should use `TaskCreationOptions.LongRunning` or a dedicated thread so it does not hold a pool thread.

## Q: What is thread pool starvation and what usually causes it?
Thread pool starvation is when all pool threads are blocked waiting, so new work queues up and the app slows to a crawl even though CPU usage is low.

- The usual cause is sync-over-async: calling `.Result`, `.Wait()` or `GetAwaiter().GetResult()` on tasks inside request or worker code.
- The pool adds threads only slowly, so a burst of blocking calls stalls everything.
- `dotnet-counters` shows a growing thread pool queue length when it happens.

The fix is to use `async` and `await` all the way through instead of blocking on tasks.

## Q: What is wrong with sharing a Dictionary between threads that add items?
`Dictionary<TKey, TValue>` is not thread-safe for writes, so concurrent adds can corrupt its internal state, lose entries, throw strange exceptions or even cause infinite loops.

```csharp
var cache = new ConcurrentDictionary<string, Product>();

Product p = cache.GetOrAdd(sku, key => LoadProduct(key));
cache.AddOrUpdate(sku, p, (key, old) => p);
```

- Use `ConcurrentDictionary` or protect a normal dictionary with a lock.
- Note that the factory passed to `GetOrAdd` may run more than once under contention, so it should have no side effects.

## Q: What is the Interlocked class used for in .NET?
`Interlocked` performs simple operations such as increment, add, exchange and compare-and-swap on a shared variable atomically, without the cost of a full lock.

- `count++` on a shared field is not atomic: two threads can read the same value, and one update is lost.
- `Interlocked.Increment(ref count)` does the read, add and write as one indivisible step.
- `Interlocked.CompareExchange` sets a value only if it still equals what you expect, which is the building block of lock-free code.

Use `Interlocked` for counters and flags; use a lock when several fields must change together.

## Q: How do I use a CancellationToken in .NET?
Accept a `CancellationToken` parameter, pass it to every async call you make, and check it in long loops, so callers can stop the work early.

```csharp
public async Task ExportAsync(IEnumerable<int> ids, CancellationToken ct)
{
    foreach (var id in ids)
    {
        ct.ThrowIfCancellationRequested();
        var order = await repository.GetAsync(id, ct);
        await writer.WriteAsync(order, ct);
    }
}
```

- Cancellation is cooperative: nothing stops unless the code checks the token.
- A cancelled operation throws `OperationCanceledException`, which callers usually treat as a normal stop, not an error.

## Q: What is the difference between xUnit, NUnit and MSTest?
All three are mature .NET test frameworks run by `dotnet test`; they mainly differ in attribute names and how they handle setup and test class instances.

- xUnit: `[Fact]` and `[Theory]`, a new class instance per test, setup in the constructor and cleanup in `Dispose`.
- NUnit: `[Test]` and `[TestCase]`, with `[SetUp]` and `[TearDown]` methods and a rich assertion model.
- MSTest: `[TestMethod]` and `[DataRow]`, with `[TestInitialize]`, made by the .NET team.

Pick whichever the team already knows; the testing ideas are the same.

## Q: How do I write a parameterized unit test in xUnit?
Mark the method with `[Theory]` and add one `[InlineData]` attribute per set of inputs; xUnit runs the test once for each row.

```csharp
public class DiscountTests
{
    [Theory]
    [InlineData(100, 0)]
    [InlineData(500, 25)]
    [InlineData(1000, 100)]
    public void Discount_depends_on_order_total(int total, int expected)
    {
        Assert.Equal((decimal)expected, new DiscountCalculator().For(total));
    }
}
```

Use `[Fact]` for a test with no parameters. For complex objects, use `[MemberData]` pointing to a static property that returns the rows.

## Q: What is the difference between a mock, a stub and a fake in unit testing?
All three are test doubles, objects that stand in for a real dependency: a stub returns canned answers, a mock also verifies how it was called, and a fake is a simple working implementation.

- Stub: `GetPrice` always returns 10, so the test controls the input.
- Mock: the test asserts that `SendEmail` was called exactly once.
- Fake: an in-memory repository backed by a `List<T>` instead of a real database.

Prefer checking results and state over verifying many calls, because call-by-call checks break whenever the implementation changes.

## Q: How do I mock an interface in a unit test using Moq?
Create a `Mock<T>` for the interface, set up the members your code calls, pass `mock.Object` into the class under test, and optionally verify calls afterwards.

```csharp
var repo = new Mock<IOrderRepository>();
repo.Setup(r => r.GetAsync(42))
    .ReturnsAsync(new Order { Id = 42, Total = 80m });

var service = new InvoiceService(repo.Object);
var invoice = await service.CreateAsync(42);

Assert.Equal(80m, invoice.Amount);
repo.Verify(r => r.SaveAsync(It.IsAny<Order>()), Times.Never);
```

NSubstitute and FakeItEasy offer the same ideas with different syntax. Mocks work best on interfaces you own.

## Q: How do I run only some of my tests with dotnet test?
Use the `--filter` option with a property such as the test name, class name or a category trait, so only matching tests run.

```bash
dotnet test --filter "FullyQualifiedName~OrderTests"
dotnet test --filter "Category=Integration"
dotnet test --filter "Category!=Slow"
dotnet test --logger "trx" --collect "XPlat Code Coverage"
```

- `~` means contains, `=` means equals and `!=` excludes.
- In xUnit, add categories with `[Trait("Category", "Integration")]`.
- The last line writes a results file and collects code coverage, which is common in CI pipelines.

## Q: How do I unit test code that depends on the current time?
Inject `TimeProvider` instead of calling `DateTime.UtcNow`; production uses `TimeProvider.System`, and tests use a fake provider whose time you control.

```csharp
public class TrialService(TimeProvider time)
{
    public bool IsExpired(DateTimeOffset start) =>
        time.GetUtcNow() > start.AddDays(14);
}

var fake = new FakeTimeProvider(new DateTimeOffset(2026, 1, 1, 0, 0, 0, TimeSpan.Zero));
var service = new TrialService(fake);
fake.Advance(TimeSpan.FromDays(15));
Assert.True(service.IsExpired(new DateTimeOffset(2026, 1, 1, 0, 0, 0, TimeSpan.Zero)));
```

`FakeTimeProvider` comes from the `Microsoft.Extensions.TimeProvider.Testing` package.

## Q: How do I turn a class library into a NuGet package?
Add package metadata such as `PackageId`, `Version`, `Authors` and `Description` to the project file, then run `dotnet pack`, which produces a `.nupkg` file you can push to a feed.

```bash
dotnet pack -c Release
dotnet nuget push bin/Release/DotNetOffice.Guards.1.2.0.nupkg --source MyFeed
```

- Set `GenerateDocumentationFile` so XML comments show up in users' IntelliSense.
- Include a README and a license expression in the package.
- Publish a symbols package so users can debug into your code.

## Q: How should I version a .NET library with semantic versioning?
Use MAJOR.MINOR.PATCH: increase MAJOR for breaking changes, MINOR for new backward-compatible features, and PATCH for backward-compatible bug fixes.

- Removing a public method or changing its signature is breaking, so it needs a new major version.
- Pre-release versions add a suffix, such as `2.0.0-beta.1`, and are hidden unless users opt in.
- In a `PackageReference`, `Version="2.1.0"` means "2.1.0 or higher"; NuGet picks the lowest version that satisfies all references.

Consistent versioning lets consumers upgrade patches safely and plan for major upgrades.

## Q: What is the difference between Version, AssemblyVersion and FileVersion in a .csproj file?
`Version` is the main product and package version and, by default, also feeds `AssemblyVersion` and `FileVersion`, which you can override separately.

- `AssemblyVersion` is what the runtime uses when binding assemblies; some libraries keep it at `2.0.0.0` across patches to avoid binding issues.
- `FileVersion` appears in the file properties dialog on Windows and is purely informational.
- `InformationalVersion` can carry extra text such as a commit hash.

Setting only `Version` is enough for most projects.

## Q: What is Central Package Management in .NET?
Central Package Management lets a repository define every NuGet package version in one `Directory.Packages.props` file, so all projects use the same versions.

- Turn it on in that file with `ManagePackageVersionsCentrally` set to `true`.
- List each package once as a `PackageVersion` item with its version number.
- Projects then write a `PackageReference` with only the package name and no version.

Upgrading a package becomes a one-line change, and version drift between projects disappears. A project can still override a version when it truly needs to.

## Q: What is a Directory.Build.props file used for?
`Directory.Build.props` is an MSBuild file that is imported automatically into every project in its folder and subfolders, so shared settings live in one place.

- Typical contents: `LangVersion`, `Nullable`, `TreatWarningsAsErrors`, company name and analyzer settings.
- MSBuild uses the nearest one found by walking up from each project's folder.
- A project file can still override any value it sets.
- `Directory.Build.targets` is the companion file for targets and items that must run later in the build.

Putting one at the repository root keeps dozens of project files short and consistent.

## Q: How do I enable nullable warnings for a whole project and treat them as errors?
Set `<Nullable>enable</Nullable>` in the project file and add `nullable` to `<WarningsAsErrors>`, so every possible null-reference warning fails the build.

- For an older codebase, enable it gradually with a `#nullable enable` directive at the top of each file, then switch the whole project once most warnings are fixed.
- Put the setting in `Directory.Build.props` to apply it to every project in the repository.
- Avoid silencing warnings with the `!` operator; fix the real null handling instead.

Treating them as errors stops new null bugs from creeping back in after the cleanup.

## Q: What are Roslyn analyzers and how do I make them stricter?
Analyzers are compiler plugins that report code issues such as bugs, performance problems or style violations as warnings while you type and build.

- The .NET SDK ships code-quality analyzers (CA rules) that are enabled by default.
- Set `<AnalysisLevel>latest-recommended</AnalysisLevel>` to turn on a larger rule set, and `EnforceCodeStyleInBuild` to report style rules during the build.
- An `.editorconfig` line such as `dotnet_diagnostic.CA2016.severity = error` changes the severity of one rule.
- `TreatWarningsAsErrors` makes any warning fail the build.

Third-party analyzer packages add rules for specific libraries.

## Q: What is a source generator in .NET?
A source generator is a compiler plugin that inspects your code during the build and adds new C# files to the compilation, replacing run-time reflection with code generated ahead of time.

- It can add code but cannot change the code you wrote.
- Examples in the BCL include System.Text.Json serialization contexts, `[GeneratedRegex]` and `[LoggerMessage]`.
- Benefits: faster startup, compile-time errors instead of run-time surprises, and compatibility with trimming and Native AOT.

Modern generators implement `IIncrementalGenerator` so they only redo work when relevant code changes.

## Q: What should I watch out for when making .NET code run on Windows, Linux and macOS?
Most .NET code is cross-platform, but file paths, case sensitivity, line endings and Windows-only APIs commonly break when the app moves to Linux or macOS.

- Build paths with `Path.Combine`, never hard-coded backslashes.
- Linux file names are case-sensitive, so `Config.json` and `config.json` are different files.
- Use `Environment.NewLine` or be explicit about line endings.
- Guard Windows-only APIs such as the registry with `OperatingSystem.IsWindows()`; the platform analyzer warns when you forget.

Run your tests on every target OS in CI to catch these early.

## Q: What is dotnet-counters used for?
`dotnet-counters` is a command-line tool that shows live performance metrics of a running .NET process, such as CPU usage, GC heap size, allocation rate, exception count and thread pool queue length.

```bash
dotnet tool install --global dotnet-counters
dotnet-counters ps
dotnet-counters monitor --name MyApp --counters System.Runtime
```

- It is a lightweight first check in production, since it adds little overhead.
- A rising heap size suggests a memory leak; a growing thread pool queue suggests starvation.
- Use `collect` instead of `monitor` to save the values to a file.

## Q: When should I use dotnet-trace versus dotnet-dump?
Use `dotnet-trace` to record what the app does over time, such as CPU hot paths and runtime events, and `dotnet-dump` to capture a snapshot of process memory for leaks, hangs or crashes.

- `dotnet-trace collect --process-id 1234` writes a trace file you can open in Visual Studio or PerfView, or convert with `--format speedscope`.
- `dotnet-dump collect` saves a dump, and `dotnet-dump analyze` opens it with commands such as `dumpheap -stat` and `clrstack`.
- Both work on Linux, macOS and Windows without installing a full debugger.

Start with `dotnet-counters` to see which kind of problem you have.
