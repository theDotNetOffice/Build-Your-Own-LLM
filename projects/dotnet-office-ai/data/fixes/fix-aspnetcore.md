# Topic: ASP.NET Core

## Q: How do I turn on validation with app.UseAutoValidation() in ASP.NET Core?
ASP.NET Core has no `UseAutoValidation` middleware; for controllers, validation happens automatically when the controller has the `[ApiController]` attribute.

- With `[ApiController]`, an invalid model returns a 400 response with the validation errors before your action runs.
- Data annotations such as `[Required]` and `[Range]` describe the rules on the model.
- For more complex rules, many teams add a validation library or an endpoint filter.

## Q: How do I set the Kestrel port with a [ListenOn] attribute?
There is no `[ListenOn]` attribute; Kestrel's address and port come from configuration or from code in `Program.cs`.

- Set the `ASPNETCORE_URLS` environment variable, or pass `--urls` on the command line.
- Configure endpoints under `Kestrel:Endpoints` in `appsettings.json`.
- In code, configure Kestrel's options in `Program.cs`.

```csharp
builder.WebHost.ConfigureKestrel(options => options.ListenLocalhost(5050));
```

## Q: How do I read the raw request body with Request.BodyText in ASP.NET Core?
`HttpRequest` has no `BodyText` property; the body is a stream, `Request.Body`, which you read with a `StreamReader`.

- In most APIs you never read it by hand, because model binding with `[FromBody]` reads it for you.
- The body stream can be read only once, unless you call `Request.EnableBuffering()` first.
- Keep body reads async, so the server thread is free while the data arrives.

```csharp
using var reader = new StreamReader(Request.Body);
string text = await reader.ReadToEndAsync();
```

## Q: Why does an ASP.NET Core app need IIS to run?
It does not: ASP.NET Core includes its own cross-platform web server, Kestrel, so the app can run on its own on Windows, Linux or macOS.

- IIS, Nginx or a cloud load balancer can sit in front as a reverse proxy, but that is optional.
- A reverse proxy is often used for TLS certificates, many sites on one machine, or extra protection.
- `dotnet run` or `dotnet MyApp.dll` starts Kestrel directly, which is how containers usually run it.

## Q: Why must every ASP.NET Core app have a Startup.cs file?
It does not have to: since .NET 6, the default templates set up the whole app in `Program.cs` with `WebApplication.CreateBuilder`, and `Startup.cs` is optional.

- Services are registered on `builder.Services`, and middleware is added on `app`.
- Older apps with a `Startup` class still work, so you can move to the new style step by step.
- Both styles build the same pipeline; the newer one only needs less code.
