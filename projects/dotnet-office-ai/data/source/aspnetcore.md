# Topic: ASP.NET Core

## Q: What does Program.cs do in an ASP.NET Core 8 application?
Program.cs is the entry point where you register services, build the app and set up the request pipeline, all in top-level statements.
- The first half uses `WebApplication.CreateBuilder(args)` to add services to dependency injection and read configuration.
- `builder.Build()` creates the `WebApplication`.
- The second half adds middleware and maps endpoints, then `app.Run()` starts the server.

```csharp
var builder = WebApplication.CreateBuilder(args);
builder.Services.AddControllers();

var app = builder.Build();
app.UseHttpsRedirection();
app.MapControllers();
app.Run();
```

## Q: What is a sensible order for the common built-in middleware in a web API?
A typical order is exception handling, HSTS, HTTPS redirection, static files, routing, CORS, authentication, authorization, rate limiting or custom middleware, then endpoints.

```csharp
app.UseExceptionHandler();
if (!app.Environment.IsDevelopment()) app.UseHsts();
app.UseHttpsRedirection();
app.UseStaticFiles();
app.UseRouting();
app.UseCors();
app.UseAuthentication();
app.UseAuthorization();
app.UseRateLimiter();
app.MapControllers();
```

Error handling goes first to catch everything, and authentication must always come before authorization. `UseRouting` is optional in .NET 6+, but calling it explicitly makes the order obvious.

## Q: How do I write custom middleware as a class in ASP.NET Core?
Create a class with a constructor that takes a `RequestDelegate` and an `InvokeAsync(HttpContext)` method, then register it with `app.UseMiddleware<T>()`.

```csharp
public class TimingMiddleware(RequestDelegate next, ILogger<TimingMiddleware> logger)
{
    public async Task InvokeAsync(HttpContext context)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        await next(context);
        logger.LogInformation("{Path} took {Ms} ms", context.Request.Path, sw.ElapsedMilliseconds);
    }
}
// Program.cs
app.UseMiddleware<TimingMiddleware>();
```

Code before `await next(context)` runs on the way in, and code after it runs on the way out.

## Q: What is the difference between app.Use, app.Run and app.Map?
`app.Use` adds middleware that can call the next component, `app.Run` adds terminal middleware that ends the pipeline, and `app.Map` branches the pipeline by path prefix.
- `Use` receives a `next` delegate; skipping it short-circuits the request.
- `Run` never calls anything after it, so middleware registered later for that path never runs.
- `Map("/admin", branch => ...)` builds a separate mini-pipeline for requests starting with that path.

Do not confuse `Map` with `MapGet` or `MapPost`, which register endpoints with routing rather than branching the pipeline.

## Q: My [Authorize] endpoints always return 401 even with a valid token. The code calls UseAuthorization before UseAuthentication. What is wrong?
Authentication must run before authorization, so swap the two calls; otherwise the user is still anonymous when the authorization middleware checks access.
- `UseAuthentication` reads the cookie or token and sets `HttpContext.User`.
- `UseAuthorization` then checks policies against that user.

```csharp
app.UseAuthentication();
app.UseAuthorization();
app.MapControllers();
```

Also confirm that `AddAuthentication` registers the right default scheme, for example `JwtBearerDefaults.AuthenticationScheme`, or the token is never read even with the correct order.

## Q: How does endpoint routing work in ASP.NET Core?
Endpoint routing matches the incoming URL and HTTP method to a registered endpoint early in the pipeline, then runs that endpoint at the end.
- The routing middleware picks the endpoint and stores it on `HttpContext`, so later middleware such as authorization and CORS can read its metadata, like `[Authorize]`.
- The endpoint middleware executes the chosen handler.
- Endpoints come from `MapControllers`, `MapRazorPages`, `MapGet`, `MapHub` and similar calls.

This two-step design is why authorization middleware sits between routing and the endpoints: it needs to know which endpoint was selected.

## Q: What are route constraints and how do I use them?
Route constraints restrict which values a route parameter accepts, so a URL only matches when the segment fits the rule, such as an integer or a GUID.

```csharp
app.MapGet("/products/{id:int}", (int id) => $"Product {id}");
app.MapGet("/products/{slug:alpha:minlength(3)}", (string slug) => $"Slug {slug}");
app.MapGet("/orders/{orderId:guid}", (Guid orderId) => orderId);
```

- Common constraints include `int`, `guid`, `bool`, `alpha`, `minlength`, `range(1,100)` and `regex(...)`.
- When no route matches, the client gets 404, not 400.

Use constraints to separate similar routes, not as input validation. For real validation, accept the value and return a clear 400 error.

## Q: What is attribute routing in ASP.NET Core controllers?
Attribute routing defines URLs directly on controllers and actions with attributes like `[Route]` and `[HttpGet]`, instead of a central route table.

```csharp
[ApiController]
[Route("api/[controller]")]
public class OrdersController : ControllerBase
{
    [HttpGet("{id:int}")]
    public IActionResult Get(int id) => Ok(id);

    [HttpPost]
    public IActionResult Create(OrderDto dto) => Ok();
}
```

- `[controller]` is a token replaced with the controller name minus "Controller", so this becomes `api/orders`.
- Action templates are combined with the controller template.

Web APIs marked with `[ApiController]` must use attribute routing.

## Q: What does the [ApiController] attribute add to a controller?
`[ApiController]` turns on API-friendly behaviours: automatic 400 responses for invalid models, binding source inference, ProblemDetails for error codes and a requirement for attribute routing.
- If `ModelState` is invalid, the action is not called and a validation ProblemDetails response is returned.
- Complex type parameters are assumed `[FromBody]`, and `IFormFile` parameters are treated as form data.
- Error results like `NotFound()` return a ProblemDetails body.

You can apply it to a base controller or the whole assembly so every API controller gets the same behaviour.

## Q: What are filters in ASP.NET Core MVC?
Filters are hooks that run code before or after specific stages of MVC action processing, such as authorization, model binding, the action itself and result execution.
- The main types are authorization, resource, action, exception and result filters, running roughly in that order.
- They are good for cross-cutting work that needs MVC context, such as the action arguments or the result.
- Filters can be applied globally, per controller or per action.

Minimal APIs have a similar idea called endpoint filters, which implement `IEndpointFilter`.

## Q: When should I use a filter instead of middleware?
Use a filter when the logic needs MVC details such as action arguments, model state or the action result; use middleware when it applies to every request regardless of endpoint.
- Middleware sees only `HttpContext` and runs for static files, health checks and anything else.
- Filters run only for controller actions or Razor Pages, after the endpoint is chosen and model binding has happened.
- Validation checks, auditing of action parameters and result wrapping fit filters well.

Request timing, correlation IDs and security headers usually fit middleware better.

## Q: Write an action filter that logs how long each controller action takes.
Implement `IAsyncActionFilter`, start a timer, await the next delegate, then log the elapsed time.

```csharp
public class ActionTimingFilter(ILogger<ActionTimingFilter> logger) : IAsyncActionFilter
{
    public async Task OnActionExecutionAsync(ActionExecutingContext context, ActionExecutionDelegate next)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        await next();
        logger.LogInformation("{Action} ran in {Ms} ms",
            context.ActionDescriptor.DisplayName, sw.ElapsedMilliseconds);
    }
}
// Program.cs
builder.Services.AddControllers(o => o.Filters.Add<ActionTimingFilter>());
```

Registering it with `Filters.Add<T>()` makes it global and lets dependency injection supply the logger.

## Q: What is the difference between an exception filter and global exception handling middleware?
An exception filter only catches exceptions thrown inside MVC actions and filters, while exception handling middleware catches errors from the whole pipeline.
- Errors in routing, other middleware, minimal API endpoints or result serialization are invisible to an exception filter.
- Middleware with `UseExceptionHandler` and `IExceptionHandler` gives one place for all errors.
- An exception filter is still useful when the response depends on the specific controller or action.

For most APIs, prefer global middleware and keep exception filters for rare action-specific cases.

## Q: When would I use a result filter in ASP.NET Core MVC?
Use a result filter when you need to change or inspect the response just before or after the action result executes, such as adding headers or wrapping output.
- `OnResultExecuting` runs before the result writes the response, so headers can still be changed.
- `OnResultExecuted` runs after the response started, so it is only good for logging.
- Result filters run only when the action produced a result successfully.

```csharp
public class AddVersionHeaderFilter : IResultFilter
{
    public void OnResultExecuting(ResultExecutingContext ctx) =>
        ctx.HttpContext.Response.Headers["X-Api-Version"] = "1.0";
    public void OnResultExecuted(ResultExecutedContext ctx) { }
}
```

## Q: What is the difference between IActionResult and ActionResult<T>?
`IActionResult` can return any result but hides the success type, while `ActionResult<T>` lets you return either a `T` or an error result and documents the success type.

```csharp
[HttpGet("{id}")]
public async Task<ActionResult<Product>> Get(int id)
{
    var product = await _db.Products.FindAsync(id);
    if (product is null) return NotFound();
    return product;
}
```

- With `ActionResult<T>`, returning `product` directly is converted to a 200 response.
- OpenAPI tools can infer the response schema without extra `[ProducesResponseType]` attributes.

Use `ActionResult<T>` for most API actions that return data.

## Q: What are TypedResults in minimal APIs and why use them?
`TypedResults` creates strongly typed result objects like `Ok<T>` and `NotFound`, which give better OpenAPI metadata and easier unit testing than the untyped `Results` helpers.

```csharp
app.MapGet("/todos/{id}", async Task<Results<Ok<Todo>, NotFound>> (int id, AppDb db) =>
    await db.Todos.FindAsync(id) is Todo todo
        ? TypedResults.Ok(todo)
        : TypedResults.NotFound());
```

- `Results<Ok<Todo>, NotFound>` lists every possible outcome, so the OpenAPI document shows both responses.
- In a unit test you can check the returned type directly, without running an HTTP server.

`Results.Ok(...)` returns plain `IResult`, so tools cannot see the response type.

## Q: How do data annotations validate a model in ASP.NET Core?
Data annotation attributes such as `[Required]` and `[Range]` describe rules on model properties, and model validation checks them after binding and records errors in `ModelState`.

```csharp
public class CreateUserDto
{
    [Required, StringLength(50)]
    public string Name { get; set; } = "";

    [Required, EmailAddress]
    public string Email { get; set; } = "";

    [Range(18, 120)]
    public int Age { get; set; }
}
```

- With `[ApiController]`, invalid models get an automatic 400 response.
- Without it, check `ModelState.IsValid` yourself.

Validation also runs on nested objects and collections inside the model.

## Q: What response does a client get when model validation fails in an [ApiController]?
The client gets a 400 Bad Request with a `ValidationProblemDetails` JSON body that lists each invalid field and its error messages, and your action never runs.

```json
{
  "title": "One or more validation errors occurred.",
  "status": 400,
  "errors": {
    "Email": ["The Email field is not a valid e-mail address."]
  }
}
```

You can customise this by setting `InvalidModelStateResponseFactory` in `ConfigureApiBehaviorOptions`, or turn it off with `SuppressModelStateInvalidFilter` if you want to handle errors yourself.

## Q: How do I write a custom validation attribute?
Inherit from `ValidationAttribute` and override `IsValid`, returning `ValidationResult.Success` or a `ValidationResult` with an error message.

```csharp
public class FutureDateAttribute : ValidationAttribute
{
    protected override ValidationResult? IsValid(object? value, ValidationContext context)
    {
        if (value is DateTime date && date <= DateTime.UtcNow)
            return new ValidationResult($"{context.DisplayName} must be in the future.");
        return ValidationResult.Success;
    }
}
// Usage: [FutureDate] public DateTime DeliveryDate { get; set; }
```

Return success for `null` so the attribute works together with `[Required]` instead of duplicating its job.

## Q: When should I use IValidatableObject instead of validation attributes?
Use `IValidatableObject` when a rule involves several properties of the same model, such as an end date that must come after a start date.
- Implement `Validate(ValidationContext)` on the model and `yield return` a `ValidationResult` for each failure.
- It runs only after all property attributes pass.
- Pass member names so the error is attached to the right field in the response.

```csharp
public IEnumerable<ValidationResult> Validate(ValidationContext ctx)
{
    if (EndDate <= StartDate)
        yield return new ValidationResult("End date must be after start date.", [nameof(EndDate)]);
}
```

## Q: What is ProblemDetails in ASP.NET Core?
ProblemDetails is a standard JSON shape for HTTP API errors, with fields like `type`, `title`, `status`, `detail` and `instance`, returned with the `application/problem+json` content type.
- It gives every client one predictable error format instead of a different shape per endpoint.
- You can add extra fields, such as a trace ID, through the `Extensions` dictionary.
- ASP.NET Core creates it automatically for many errors when `AddProblemDetails()` is registered.

```json
{ "type": "about:blank", "title": "Not Found", "status": 404, "detail": "Order 42 was not found." }
```

## Q: How do I make every error response in my API use ProblemDetails?
Register `AddProblemDetails()` and add the exception handler and status code pages middleware, so both exceptions and empty error responses produce ProblemDetails bodies.

```csharp
builder.Services.AddProblemDetails();

var app = builder.Build();
app.UseExceptionHandler();
app.UseStatusCodePages();
```

- `UseExceptionHandler` turns unhandled exceptions into a 500 ProblemDetails response.
- `UseStatusCodePages` fills empty 4xx and 5xx responses, such as a 404 from no matching route.

You can use `CustomizeProblemDetails` in the options to add a trace ID to every error.

## Q: How do I implement global exception handling with IExceptionHandler?
Create a class implementing `IExceptionHandler`, register it with `AddExceptionHandler<T>()`, and add `app.UseExceptionHandler()` so it handles any unhandled exception in the pipeline.

```csharp
public class GlobalExceptionHandler(ILogger<GlobalExceptionHandler> logger) : IExceptionHandler
{
    public async ValueTask<bool> TryHandleAsync(HttpContext ctx, Exception ex, CancellationToken ct)
    {
        logger.LogError(ex, "Unhandled error");
        ctx.Response.StatusCode = StatusCodes.Status500InternalServerError;
        await ctx.Response.WriteAsJsonAsync(new { title = "Something went wrong" }, ct);
        return true;
    }
}
// builder.Services.AddExceptionHandler<GlobalExceptionHandler>(); builder.Services.AddProblemDetails();
```

Returning `true` means the error was handled; `false` passes it to the next handler.

## Q: Why should the developer exception page never be shown in production?
The developer exception page shows stack traces, source lines, headers and sometimes configuration, which gives attackers detailed information about your code and environment.
- In .NET 6+, it is enabled automatically only when the environment is Development.
- In production, use `UseExceptionHandler` to return a generic error message or ProblemDetails.
- Log the full exception on the server so developers can still investigate.

If you ever see stack traces in a live app, check that `ASPNETCORE_ENVIRONMENT` is not set to Development on the server.

## Q: How do I write log messages from a controller in ASP.NET Core?
Inject `ILogger<T>` through the constructor and call methods like `LogInformation` or `LogWarning`, using message templates with named placeholders.

```csharp
public class OrdersController(ILogger<OrdersController> logger) : ControllerBase
{
    [HttpPost]
    public IActionResult Create(OrderDto dto)
    {
        logger.LogInformation("Creating order for customer {CustomerId}", dto.CustomerId);
        return Ok();
    }
}
```

- The generic type sets the log category, so you can filter logs per class in `appsettings.json`.
- Named placeholders become structured fields that log tools can search.

## Q: How do I add a correlation ID to every log line for a single request?
Use a small middleware that reads or creates a correlation ID and opens a logging scope with it, so every log written during that request includes the ID.

```csharp
app.Use(async (ctx, next) =>
{
    var id = ctx.Request.Headers["X-Correlation-ID"].FirstOrDefault() ?? Guid.NewGuid().ToString();
    ctx.Response.Headers["X-Correlation-ID"] = id;
    var logger = ctx.RequestServices.GetRequiredService<ILogger<Program>>();
    using (logger.BeginScope(new Dictionary<string, object> { ["CorrelationId"] = id }))
    {
        await next(ctx);
    }
});
```

Scope data appears only if the logging provider has scopes enabled, which most structured providers support. ASP.NET Core also adds a built-in `TraceId` to scopes.

## Q: How can I log request and response details without writing my own middleware?
Use the built-in HTTP logging middleware by calling `AddHttpLogging` and `UseHttpLogging`, choosing which fields to record.

```csharp
builder.Services.AddHttpLogging(o =>
{
    o.LoggingFields = HttpLoggingFields.RequestPropertiesAndHeaders
                    | HttpLoggingFields.ResponseStatusCode
                    | HttpLoggingFields.Duration;
});
var app = builder.Build();
app.UseHttpLogging();
```

- Set the `Microsoft.AspNetCore.HttpLogging` category to `Information` in configuration, or nothing is written.
- Avoid logging bodies and auth headers in production, because they can contain passwords, tokens or personal data, and body logging slows requests.

## Q: What is wrong with logging using string interpolation like logger.LogInformation($"User {id} logged in")?
Interpolation builds the final string before logging, so you lose the structured `id` field and always pay for formatting, even when that log level is disabled.

Use a message template instead:

```csharp
// Avoid
logger.LogInformation($"User {userId} logged in");

// Prefer
logger.LogInformation("User {UserId} logged in", userId);
```

- With a template, log tools store `UserId` as a searchable property.
- The template text stays constant, so similar messages group together in dashboards.

For very hot paths, the `[LoggerMessage]` source generator avoids extra allocations entirely.

## Q: How does ASP.NET Core decide which environment it is running in?
It reads the `ASPNETCORE_ENVIRONMENT` variable, falling back to `DOTNET_ENVIRONMENT`, and if neither is set it assumes Production.
- Built-in names are Development, Staging and Production, but any name works.
- Locally, `launchSettings.json` usually sets Development for you; that file is not used when the app is published.
- On servers, set the variable in the host, such as Docker, IIS or Azure App Service settings.

Defaulting to Production is a safe choice: if you forget to set it, the app hides detailed errors.

## Q: If the same setting is in appsettings.json and an environment variable, which value wins?
The environment variable wins, because the default configuration loads sources in order and later sources override earlier ones.
- Default order: `appsettings.json`, then `appsettings.{Environment}.json`, then user secrets in Development, then environment variables, then command-line arguments.
- Nested keys use a double underscore in environment variables, because colons are not allowed on every platform.

```bash
export ConnectionStrings__Default="Server=prod-db;Database=Shop;Trusted_Connection=True"
dotnet MyApi.dll
```

This layering lets you keep safe defaults in files and override them per server.

## Q: What are user secrets and when should I use them?
User secrets store development-only settings such as API keys in a JSON file in your user profile, outside the project folder, so they never get committed to source control.

```bash
dotnet user-secrets init
dotnet user-secrets set "Stripe:ApiKey" "sk_test_123"
dotnet user-secrets list
```

- They are read through normal configuration, so `builder.Configuration["Stripe:ApiKey"]` works.
- By default they load only in the Development environment.
- The file is plain text, not encrypted, so they are a convenience, not a vault.

In production, use environment variables or a secret store such as Azure Key Vault.

## Q: Why is storing a production database password in appsettings.json a bad idea?
The file is usually committed to source control and copied into builds, so anyone with repository or artifact access can read the password.
- Old commits keep the secret forever, even after you delete it.
- Use environment variables, a managed identity or a secret store such as Azure Key Vault for production.
- Keep only placeholder or local values in `appsettings.json`.

If a secret was ever committed, treat it as leaked: rotate the password, then remove it from the file.

## Q: How do I bind a configuration section to a strongly typed class with the options pattern?
Create a class whose properties match the section's keys, register it with `Configure<T>` or `AddOptions<T>().Bind(...)`, and inject `IOptions<T>` where you need it.

```csharp
public class SmtpOptions
{
    public string Host { get; set; } = "";
    public int Port { get; set; } = 25;
}
builder.Services.Configure<SmtpOptions>(builder.Configuration.GetSection("Smtp"));

public class EmailSender(IOptions<SmtpOptions> options)
{
    private readonly SmtpOptions _smtp = options.Value;
}
```

This gives you typed, testable settings instead of magic strings scattered through the code.

## Q: What is the difference between IOptions, IOptionsSnapshot and IOptionsMonitor?
`IOptions<T>` reads settings once for the app's lifetime, `IOptionsSnapshot<T>` re-reads them per request, and `IOptionsMonitor<T>` always gives the current value and can notify on changes.
- `IOptions<T>` is a singleton; configuration changes after startup are ignored.
- `IOptionsSnapshot<T>` is scoped, so it cannot be injected into singletons.
- `IOptionsMonitor<T>` is a singleton with `CurrentValue` and an `OnChange` callback, good for background services.

Reloading only happens if the configuration source supports it, as JSON files do by default.

## Q: How do I make the app fail at startup when required settings are missing?
Use `AddOptions<T>()` with `ValidateDataAnnotations()` and `ValidateOnStart()`, so invalid settings throw during startup instead of on the first request that uses them.

```csharp
public class PaymentOptions
{
    [Required, Url] public string BaseUrl { get; set; } = "";
    [Range(1, 60)] public int TimeoutSeconds { get; set; }
}

builder.Services.AddOptions<PaymentOptions>()
    .BindConfiguration("Payment")
    .ValidateDataAnnotations()
    .ValidateOnStart();
```

For rules that attributes cannot express, add `.Validate(o => ..., "message")`. Failing fast stops a broken deployment before it receives traffic.

## Q: What is Kestrel in ASP.NET Core?
Kestrel is the cross-platform web server built into ASP.NET Core that listens for HTTP requests and passes them to your app; every ASP.NET Core project uses it by default.
- It supports HTTP/1.1, HTTP/2, HTTP/3 and HTTPS.
- It is fast and can face the internet directly.
- You configure ports, certificates and limits in `appsettings.json` under the `Kestrel` section or in code with `ConfigureKestrel`.

When hosted in IIS in-process, IIS takes Kestrel's place as the server, but the rest of your app works the same.

## Q: Why would I put a reverse proxy like Nginx or IIS in front of Kestrel?
A reverse proxy is a server that receives client requests and forwards them to your app; it adds features such as load balancing, TLS termination and hosting several apps on one port.
- One proxy can route `api.example.com` and `shop.example.com` to different apps on the same machine.
- It can handle certificates, compression and caching centrally.
- It adds an extra layer that limits direct exposure of the app process.

Kestrel can run alone, but most production setups, including containers behind a load balancer, have some proxy in front.

## Q: Behind a reverse proxy, my app sees every request as HTTP and logs the proxy's IP. How do I fix it?
Enable the forwarded headers middleware so the app reads `X-Forwarded-For` and `X-Forwarded-Proto` from the proxy and restores the real client IP and scheme.

```csharp
builder.Services.Configure<ForwardedHeadersOptions>(o =>
{
    o.ForwardedHeaders = ForwardedHeaders.XForwardedFor | ForwardedHeaders.XForwardedProto;
    o.KnownProxies.Add(System.Net.IPAddress.Parse("10.0.0.5"));
});

var app = builder.Build();
app.UseForwardedHeaders();
```

- Call `UseForwardedHeaders` early, before HTTPS redirection and authentication.
- Only trust known proxies, or clients could fake their IP address with the header.

## Q: What is HSTS and why is UseHsts usually skipped in Development?
HSTS (HTTP Strict Transport Security) is a response header that tells browsers to use only HTTPS for your domain for a set time, even if the user types http.
- `app.UseHsts()` adds the `Strict-Transport-Security` header to responses.
- Browsers cache the rule, so on localhost it could break other local sites that use plain HTTP.
- That is why templates enable it only outside Development.

Start with a short max-age in production, then increase it once you are sure every subdomain supports HTTPS.

## Q: Should my app use cookie authentication or token authentication?
Use cookies for server-rendered web apps and same-site browser front ends, and use bearer tokens for APIs called by mobile apps, other services or third parties.
- Cookies are sent automatically by the browser and can be `HttpOnly`, so JavaScript cannot read them, but they need CSRF protection.
- Bearer tokens are sent explicitly in the `Authorization` header, which suits non-browser clients and cross-domain APIs.
- Storing tokens in browser `localStorage` exposes them to cross-site scripting attacks.

For single-page apps on the same site, a backend-issued secure cookie is often the safer choice.

## Q: How do I set up cookie authentication in ASP.NET Core?
Register the cookie scheme with `AddAuthentication().AddCookie()`, add the auth middleware, and sign users in by calling `HttpContext.SignInAsync` with a `ClaimsPrincipal`.

```csharp
builder.Services.AddAuthentication(CookieAuthenticationDefaults.AuthenticationScheme)
    .AddCookie(o => { o.LoginPath = "/login"; o.ExpireTimeSpan = TimeSpan.FromHours(8); });

// In the login handler, after checking the password:
var claims = new List<Claim> { new(ClaimTypes.Name, user.Email), new(ClaimTypes.Role, "Admin") };
var identity = new ClaimsIdentity(claims, CookieAuthenticationDefaults.AuthenticationScheme);
await HttpContext.SignInAsync(CookieAuthenticationDefaults.AuthenticationScheme, new ClaimsPrincipal(identity));
```

Call `SignOutAsync` to log out. The cookie is encrypted and `HttpOnly` by default.

## Q: What is claims-based authorization?
Claims-based authorization grants access by checking facts about the user, called claims, such as their department, subscription level or permissions, rather than only their name.
- A claim is a key-value pair, like `department = Finance`, issued by a trusted source when the user signs in.
- Claims live on `HttpContext.User` as a `ClaimsPrincipal`.
- Policies check claims, for example "requires a `permission` claim with value `reports.read`".

This is more flexible than roles because you can combine any user facts into rules without new role names.

## Q: How do I create and use an authorization policy?
Define a named policy in `AddAuthorization` with its requirements, then apply it with `[Authorize(Policy = "...")]` or `RequireAuthorization("...")`.

```csharp
builder.Services.AddAuthorizationBuilder()
    .AddPolicy("FinanceOnly", p => p.RequireClaim("department", "Finance"))
    .AddPolicy("AdminOrManager", p => p.RequireRole("Admin", "Manager"));

app.MapGet("/reports", () => "Secret numbers")
   .RequireAuthorization("FinanceOnly");

// Controller: [Authorize(Policy = "FinanceOnly")]
```

Policies keep rules in one place, so changing who can see reports means editing one line instead of every controller.

## Q: How does role-based authorization work, and what does Roles = "Admin,Manager" mean?
Role-based authorization checks role claims on the user, and a comma-separated list means the user needs any one of those roles, not all of them.

```csharp
[Authorize(Roles = "Admin,Manager")]   // Admin OR Manager
public class ReportsController : ControllerBase { }

[Authorize(Roles = "Admin")]
[Authorize(Roles = "Auditor")]         // Admin AND Auditor
public class AuditController : ControllerBase { }
```

- Stacking separate `[Authorize]` attributes requires every one to pass.
- Roles come from role claims, set by Identity or your token issuer.

For larger apps, wrap role checks in named policies so the rules live in one place.

## Q: How do I write a custom authorization requirement and handler?
Create a class implementing `IAuthorizationRequirement`, a handler inheriting `AuthorizationHandler<TRequirement>` that calls `context.Succeed`, register the handler, and add the requirement to a policy.

```csharp
public record MinimumAgeRequirement(int Age) : IAuthorizationRequirement;

public class MinimumAgeHandler : AuthorizationHandler<MinimumAgeRequirement>
{
    protected override Task HandleRequirementAsync(AuthorizationHandlerContext ctx, MinimumAgeRequirement req)
    {
        var birth = ctx.User.FindFirst(ClaimTypes.DateOfBirth)?.Value;
        if (DateTime.TryParse(birth, out var d) && d.AddYears(req.Age) <= DateTime.Today) ctx.Succeed(req);
        return Task.CompletedTask;
    }
}
// builder.Services.AddSingleton<IAuthorizationHandler, MinimumAgeHandler>();
// .AddPolicy("Over18", p => p.AddRequirements(new MinimumAgeRequirement(18)));
```

## Q: How do I check that a user can edit only their own documents?
Use resource-based authorization: load the document, then call `IAuthorizationService.AuthorizeAsync` with the user, the document and a policy whose handler compares the owner.

```csharp
public async Task<IActionResult> Edit(int id, [FromServices] IAuthorizationService auth)
{
    var doc = await _db.Documents.FindAsync(id);
    if (doc is null) return NotFound();

    var result = await auth.AuthorizeAsync(User, doc, "CanEditDocument");
    if (!result.Succeeded) return Forbid();

    return Ok(doc);
}
```

The policy's handler inherits `AuthorizationHandler<TRequirement, Document>` and checks `doc.OwnerId` against the user's ID. An attribute cannot do this, because it runs before the document is loaded.

## Q: What is a refresh token and why do APIs use one?
A refresh token is a long-lived credential used only to get new short-lived access tokens, so users stay signed in without the API accepting long-lived access tokens.
- Access tokens expire quickly, often within minutes, limiting the damage if one leaks.
- The client sends the refresh token to a token endpoint to receive a fresh pair.
- The server stores refresh tokens, so it can revoke them when a user logs out or changes their password.

Refresh tokens should be random opaque strings, not data the client can read or change.

## Q: How should a server store and rotate refresh tokens safely?
Store only a hash of each refresh token with its user, expiry and status, and issue a new refresh token every time one is used, marking the old one as used.
- Hashing means a database leak does not reveal usable tokens.
- Rotation limits how long a stolen token is useful.
- If an already-used token is presented again, treat it as theft and revoke that whole token family.
- Deliver browser refresh tokens in a `Secure`, `HttpOnly` cookie limited to the refresh endpoint path.

Also give refresh tokens an absolute lifetime so sessions eventually require a full sign-in.

## Q: What is CSRF and why does it matter for cookie-based authentication?
CSRF (cross-site request forgery) is an attack where another site tricks a signed-in user's browser into sending a request to your app, and the browser attaches your auth cookie automatically.
- The attacker cannot read the response, but can trigger actions such as changing an email or making a payment.
- It works because cookies go with every request to your domain, wherever the request started.
- Defences include antiforgery tokens and `SameSite` cookie settings.

APIs that use only bearer tokens in headers are largely protected, because browsers do not add those headers automatically.

## Q: How does antiforgery protection work in Razor Pages and MVC forms?
The server places a secret token in a hidden form field and a matching cookie, then rejects POST requests where the two values do not match.
- Razor Pages validate the token automatically on unsafe methods such as POST.
- In MVC views, the form tag helper adds the hidden field; apply `[ValidateAntiForgeryToken]` per action or `AutoValidateAntiforgeryTokenAttribute` globally.
- A malicious site cannot read the token, so its forged form fails validation.

For minimal API form endpoints in .NET 8+, add `app.UseAntiforgery()` and send the token with the form.

## Q: Do I need antiforgery tokens for a Web API that uses JWT bearer authentication?
Usually no, because the browser does not attach the `Authorization` header automatically, so a forged cross-site request arrives without a valid token.
- CSRF only works when credentials are sent automatically, such as cookies or Windows authentication.
- If your SPA stores the JWT in a cookie and the API reads it from there, you are back to cookie behaviour and need CSRF protection.
- Keep CORS strict as well, so other sites cannot call the API from JavaScript with credentials.

Check where the credential travels, not what format it has.

## Q: How do I add the built-in rate limiting middleware to an ASP.NET Core API?
Register a limiter policy with `AddRateLimiter`, add `app.UseRateLimiter()`, and apply the policy to endpoints with `RequireRateLimiting` or `[EnableRateLimiting]`.

```csharp
builder.Services.AddRateLimiter(o =>
{
    o.RejectionStatusCode = StatusCodes.Status429TooManyRequests;
    o.AddFixedWindowLimiter("fixed", opt =>
    {
        opt.PermitLimit = 20;
        opt.Window = TimeSpan.FromSeconds(10);
    });
});
var app = builder.Build();
app.UseRateLimiter();
app.MapGet("/search", () => "results").RequireRateLimiting("fixed");
```

Other built-in algorithms are sliding window, token bucket and concurrency limiters.

## Q: Why do clients get 503 instead of 429 when my rate limiter rejects a request?
The rate limiting middleware returns 503 Service Unavailable by default, so set `RejectionStatusCode` to 429 Too Many Requests in the options.

```csharp
builder.Services.AddRateLimiter(o =>
{
    o.RejectionStatusCode = StatusCodes.Status429TooManyRequests;
    o.OnRejected = (ctx, ct) =>
    {
        ctx.HttpContext.Response.Headers.RetryAfter = "10";
        return ValueTask.CompletedTask;
    };
    // add policies here
});
```

- 429 tells clients they sent too many requests and should slow down.
- A `Retry-After` header tells well-behaved clients how long to wait before trying again.

## Q: What is the difference between output caching and response caching in ASP.NET Core?
Output caching stores responses on the server under rules you control, while response caching follows HTTP cache headers and lets clients and proxies influence caching.
- Output caching ignores client `Cache-Control` headers, supports tags for removing entries and prevents many identical requests from all hitting the database at once.
- Response caching middleware obeys headers like `Cache-Control: no-cache` from clients, so it is less predictable on the server.
- `[ResponseCache]` mainly sets headers so browsers and CDNs can cache.

For caching API results on your own server, output caching is usually the better fit.

## Q: How do I cache an endpoint's response with output caching?
Register `AddOutputCache`, add `app.UseOutputCache()`, then mark endpoints with `CacheOutput()` or `[OutputCache]`, optionally using tags so you can clear related entries later.

```csharp
builder.Services.AddOutputCache();
var app = builder.Build();
app.UseOutputCache();

app.MapGet("/products", async (AppDb db) => await db.Products.ToListAsync())
   .CacheOutput(p => p.Expire(TimeSpan.FromMinutes(5)).Tag("products"));

app.MapPost("/products", async (Product p, AppDb db, IOutputCacheStore cache, CancellationToken ct) =>
{
    db.Add(p); await db.SaveChangesAsync(ct);
    await cache.EvictByTagAsync("products", ct);
});
```

By default only successful GET and HEAD responses for anonymous users are cached.

## Q: What are health checks in ASP.NET Core and how do I add one?
Health checks are endpoints that report whether the app and its dependencies, such as the database, are working, so load balancers and orchestrators can route traffic or restart instances.

```csharp
builder.Services.AddHealthChecks()
    .AddCheck("self", () => HealthCheckResult.Healthy())
    .AddDbContextCheck<AppDbContext>();

var app = builder.Build();
app.MapHealthChecks("/health");
```

- The endpoint returns 200 with "Healthy" or "Degraded", and 503 with "Unhealthy".
- `AddDbContextCheck` needs the EF Core health checks package.

Keep the endpoint fast and avoid exposing detailed error information publicly.

## Q: What is the difference between liveness and readiness health checks?
A liveness check asks "is the process alive and not stuck?", while a readiness check asks "can it serve traffic right now, with its dependencies available?"
- If liveness fails, the orchestrator restarts the container.
- If readiness fails, the instance is taken out of the load balancer but not restarted.
- Do not put database checks in liveness, or a database outage restarts every instance for no benefit.

```csharp
app.MapHealthChecks("/health/live", new HealthCheckOptions { Predicate = _ => false });
app.MapHealthChecks("/health/ready", new HealthCheckOptions { Predicate = c => c.Tags.Contains("ready") });
```

## Q: Why version a Web API, and what are the common ways to do it?
Versioning lets you change an API's contract without breaking existing clients, who keep calling the old version until they move.
- URL segment: `/api/v2/orders`, easy to see and test.
- Query string: `/api/orders?api-version=2.0`.
- Header: a custom header like `api-version: 2.0`, which keeps URLs clean.

The `Asp.Versioning` packages add these options for controllers and minimal APIs, with a default version and `api-supported-versions` response headers. Only create a new version for breaking changes; adding optional fields usually does not need one.

## Q: How do I generate OpenAPI documentation for an ASP.NET Core API?
Add an OpenAPI generator so the app produces a JSON document describing every endpoint; recent templates use the built-in `AddOpenApi` and `MapOpenApi`, while many projects use Swashbuckle.

```csharp
builder.Services.AddOpenApi();
var app = builder.Build();

if (app.Environment.IsDevelopment())
{
    app.MapOpenApi();   // serves /openapi/v1.json
}
```

- The document lists routes, parameters, request bodies and response types.
- Tools use it to show interactive docs and generate client code in TypeScript, C# and other languages.

Accurate return types, such as `ActionResult<T>` or `TypedResults`, make the document much more useful.

## Q: Should Swagger UI be enabled in production?
Usually not for public APIs, because interactive docs reveal every endpoint and make it easy for attackers to explore your API surface.
- Templates enable OpenAPI and its UI only in Development.
- If partners need docs, publish a reviewed document separately, or protect the UI with authentication.
- Internal APIs on private networks sometimes keep it on, which is a team decision.

Remember the API itself must be secure anyway; hiding docs is not a security control, only a way to reduce easy discovery.

## Q: How do I accept a file upload in an ASP.NET Core controller?
Add an `IFormFile` parameter to the action, check its size and type, then copy it to storage with a server-generated file name.

```csharp
[HttpPost("upload")]
[RequestSizeLimit(10_000_000)]
public async Task<IActionResult> Upload(IFormFile file, CancellationToken ct)
{
    if (file.Length == 0) return BadRequest("Empty file.");
    var ext = Path.GetExtension(file.FileName).ToLowerInvariant();
    if (ext is not (".png" or ".jpg")) return BadRequest("Only images allowed.");

    var path = Path.Combine("/data/uploads", $"{Guid.NewGuid()}{ext}");
    await using var stream = System.IO.File.Create(path);
    await file.CopyToAsync(stream, ct);
    return Ok();
}
```

The client must send the file as `multipart/form-data`.

## Q: Why does uploading a 50 MB file to my API fail with a 413 error?
413 Payload Too Large means the request body exceeded a size limit; Kestrel's default maximum body size is about 30 MB, so raise the limit for that endpoint.
- Use `[RequestSizeLimit(100_000_000)]` on the action, or set `MaxRequestBodySize` in Kestrel options for the whole server.
- Multipart forms also have `FormOptions.MultipartBodyLengthLimit`.
- Under IIS, `maxAllowedContentLength` in web.config applies too.

Raise limits only where needed. For very large files, stream the body instead of buffering it, or let clients upload straight to blob storage.

## Q: What security checks should I apply to file uploads?
Treat every uploaded file as untrusted: limit its size, check the allowed type, ignore the client's file name and store it outside the web root.
- Generate your own file name, because the original can contain paths like `../` or confusing characters.
- Check the extension against an allow list and, where possible, the file's first bytes (its signature).
- Never save uploads in `wwwroot`, or someone could upload a script and request it.
- Scan files with antivirus when they will be shared with other users.

Also require authentication and apply rate limits so the upload endpoint cannot be abused for storage.

## Q: How can an API stream a large list of results instead of loading everything into memory?
Return `IAsyncEnumerable<T>` from the endpoint, and ASP.NET Core writes JSON items as they arrive instead of buffering the whole list first.

```csharp
app.MapGet("/orders/export", (AppDbContext db) =>
    db.Orders.AsNoTracking()
             .OrderBy(o => o.Id)
             .AsAsyncEnumerable());
```

- Memory stays low because only a few rows exist in memory at a time.
- The client starts receiving data sooner.
- Keep the database query simple, since the connection stays open while streaming.

The client must still read a JSON array, so for very large exports a file format such as CSV written straight to the response can be simpler.

## Q: How do I run background work in an ASP.NET Core app?
Create a class that inherits `BackgroundService`, put a loop in `ExecuteAsync` that respects the cancellation token, and register it with `AddHostedService`.

```csharp
public class CleanupWorker(IServiceScopeFactory scopes, ILogger<CleanupWorker> logger) : BackgroundService
{
    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        using var timer = new PeriodicTimer(TimeSpan.FromMinutes(10));
        while (await timer.WaitForNextTickAsync(stoppingToken))
        {
            using var scope = scopes.CreateScope();
            var db = scope.ServiceProvider.GetRequiredService<AppDbContext>();
            logger.LogInformation("Running cleanup");
        }
    }
}
// builder.Services.AddHostedService<CleanupWorker>();
```

Hosted services are singletons, so create a scope for scoped services like `DbContext`.

## Q: What is wrong with starting Task.Run inside a controller action to send an email after responding?
The request's scoped services, such as `DbContext`, are disposed when the request ends, exceptions are lost silently, and the work is killed if the app shuts down.

```csharp
// Risky
_ = Task.Run(() => _emailService.SendAsync(order));
return Ok();
```

- The email service may already be disposed when the task runs.
- Nobody logs a failure, so emails can disappear without trace.

Instead, put a work item on a queue, such as a `Channel<T>`, and let a `BackgroundService` process it. For must-not-lose work, use a durable queue so jobs survive restarts.

## Q: How do I queue work from an endpoint and process it in a background service?
Register a `Channel<T>` as a singleton, write items to it from the endpoint, and read them in a `BackgroundService` with `ReadAllAsync`.

```csharp
builder.Services.AddSingleton(Channel.CreateBounded<EmailJob>(100));
builder.Services.AddHostedService<EmailWorker>();

app.MapPost("/signup", async (EmailJob job, Channel<EmailJob> queue) =>
{
    await queue.Writer.WriteAsync(job);
    return Results.Accepted();
});

public class EmailWorker(Channel<EmailJob> queue) : BackgroundService
{
    protected override async Task ExecuteAsync(CancellationToken ct)
    {
        await foreach (var job in queue.Reader.ReadAllAsync(ct)) { /* send email */ }
    }
}
```

The queue lives in memory, so jobs are lost if the process restarts.

## Q: What is SignalR in ASP.NET Core?
SignalR is a library for real-time, two-way communication, letting the server push messages to connected clients instantly, such as chat messages, notifications or live dashboards.
- It uses WebSockets when available and falls back to Server-Sent Events or long polling.
- You write a hub class with methods clients can call, and the server can call client methods.
- Clients exist for JavaScript, .NET and Java.

Use it when users must see updates without refreshing or polling, not for normal request-response data.

## Q: Write a minimal SignalR hub that broadcasts chat messages to all clients.
Create a class inheriting `Hub`, add a method that calls `Clients.All.SendAsync`, register SignalR and map the hub to a URL.

```csharp
public class ChatHub : Hub
{
    public Task SendMessage(string user, string message) =>
        Clients.All.SendAsync("ReceiveMessage", user, message);
}

// Program.cs
builder.Services.AddSignalR();
var app = builder.Build();
app.MapHub<ChatHub>("/hubs/chat");
```

A JavaScript client connects to `/hubs/chat`, calls `SendMessage` and listens for `ReceiveMessage`. Use `Clients.Group(...)` to send only to a room, and `Clients.Caller` to reply to the sender.

## Q: How do I run SignalR on several servers behind a load balancer?
Use a backplane such as Redis, or a managed service such as Azure SignalR Service, so a message sent on one server reaches clients connected to every other server.
- Each connection lives on one server, so without a backplane `Clients.All` only reaches that server's clients.
- With self-hosted servers, enable sticky sessions on the load balancer, because the connection handshake involves more than one request.
- A managed service holds the client connections itself, removing both problems.

```csharp
builder.Services.AddSignalR().AddStackExchangeRedis("localhost:6379");
```

## Q: What is gRPC and how do I host a gRPC service in ASP.NET Core?
gRPC is a high-performance remote procedure call framework that defines services in `.proto` files, sends compact binary messages over HTTP/2 and generates strongly typed client and server code.

```csharp
builder.Services.AddGrpc();
var app = builder.Build();
app.MapGrpcService<GreeterService>();

public class GreeterService : Greeter.GreeterBase
{
    public override Task<HelloReply> SayHello(HelloRequest request, ServerCallContext context) =>
        Task.FromResult(new HelloReply { Message = $"Hello {request.Name}" });
}
```

`Greeter.GreeterBase`, `HelloRequest` and `HelloReply` are generated from the `.proto` file by the `Grpc.AspNetCore` package.

## Q: When should I choose gRPC over a REST JSON API?
Choose gRPC for internal service-to-service calls that need speed, strict contracts and streaming; choose REST for public APIs and browser clients.
- gRPC messages are smaller and faster to parse than JSON, and code generation keeps both sides in sync.
- It supports client, server and two-way streaming.
- Browsers cannot call plain gRPC directly; they need gRPC-Web or a proxy.
- REST is easier to debug with simple tools and is understood by every client.

Many systems use REST at the edge and gRPC between internal microservices.

## Q: What is the difference between Razor Pages, MVC and Blazor?
Razor Pages organises server-rendered UI by page, MVC splits it into controllers and views, and Blazor builds interactive UI from C# components.
- Razor Pages: each page has a `.cshtml` file and a `PageModel` with handlers like `OnGet` and `OnPost`; simple for form-based sites.
- MVC: controllers handle requests and pick views; good when many actions share logic or when you also serve APIs.
- Blazor: reusable components that can render on the server or run in the browser through WebAssembly, avoiding a separate JavaScript framework.

All three can live in the same ASP.NET Core app.

## Q: How are static files served in ASP.NET Core, and are they protected by authorization?
`UseStaticFiles` serves files from the `wwwroot` folder, and because it usually runs before authorization, those files are public to anyone who knows the URL.
- Put CSS, JavaScript and images in `wwwroot`; a file at `wwwroot/css/site.css` is served at `/css/site.css`.
- Files outside `wwwroot` are not served unless you configure another file provider.
- For private files, store them outside `wwwroot` and return them from an endpoint marked with `[Authorize]`.

Recent versions also offer `MapStaticAssets`, which adds build-time compression and fingerprinted URLs for long caching.

## Q: How do I enable response compression in ASP.NET Core, and what is the risk with HTTPS?
Register `AddResponseCompression` and add `UseResponseCompression` early in the pipeline; compression over HTTPS is off by default because of attacks like BREACH that can leak secrets.

```csharp
builder.Services.AddResponseCompression(o =>
{
    o.EnableForHttps = true;
    o.Providers.Add<BrotliCompressionProvider>();
    o.Providers.Add<GzipCompressionProvider>();
});
var app = builder.Build();
app.UseResponseCompression();
```

- Only enable HTTPS compression for responses that do not mix secrets with user-controlled input.
- If a reverse proxy or the host already compresses responses, let it do the work instead.

## Q: How do I write an integration test for an API using WebApplicationFactory?
Reference `Microsoft.AspNetCore.Mvc.Testing`, create a `WebApplicationFactory<Program>`, and use its `HttpClient` to call real endpoints through the full pipeline in memory.

```csharp
public class ProductsTests(WebApplicationFactory<Program> factory)
    : IClassFixture<WebApplicationFactory<Program>>
{
    [Fact]
    public async Task GetProducts_ReturnsOk()
    {
        var client = factory.CreateClient();
        var response = await client.GetAsync("/api/products");
        response.EnsureSuccessStatusCode();
    }
}
// In the API project, if needed: public partial class Program { }
```

This tests routing, middleware, filters and serialization together without deploying.

## Q: How do I replace a real service with a fake one in a WebApplicationFactory test?
Call `WithWebHostBuilder` and use `ConfigureTestServices` to remove the real registration and add your fake, which runs after the app's own service setup.

```csharp
var client = factory.WithWebHostBuilder(builder =>
{
    builder.ConfigureTestServices(services =>
    {
        services.RemoveAll<IEmailSender>();
        services.AddSingleton<IEmailSender, FakeEmailSender>();
    });
}).CreateClient();
```

- `ConfigureTestServices` comes from `Microsoft.AspNetCore.TestHost`.
- The same approach swaps a SQL Server `DbContext` for a test database.

Keep external calls like email, payments and third-party APIs faked so tests are fast and repeatable.

## Q: How do I run an ASP.NET Core app in a Docker container?
Use a multi-stage Dockerfile that publishes the app with the SDK image and copies the output into the smaller ASP.NET runtime image, then build and run the container.
- The build stage runs `dotnet publish -c Release`; the final stage starts the app with `dotnet MyApi.dll`.
- Since .NET 8, the official images listen on port 8080 by default, not 80.
- Pass settings with environment variables, such as connection strings.

```bash
docker build -t myapi .
docker run -d -p 8080:8080 -e ASPNETCORE_ENVIRONMENT=Production myapi
```

The .NET SDK can also build an image without a Dockerfile using `dotnet publish` with container support.

## Q: How is an ASP.NET Core app hosted on IIS?
IIS hosts ASP.NET Core through the ASP.NET Core Module, installed with the .NET Hosting Bundle, either inside the IIS worker process (in-process) or behind IIS as a proxy to Kestrel (out-of-process).
- In-process is the default and faster, because requests do not hop between processes.
- Publishing creates a `web.config` that tells IIS to use the module.
- Set the application pool to "No Managed Code", since .NET Framework is not involved.

If the site shows a generic 500.30 error, the app failed to start; check the event log or enable stdout logging in `web.config`.

## Q: What is Azure App Service, in plain words, for an ASP.NET Core developer?
Azure App Service is a managed hosting platform: you upload your app and Microsoft runs the servers, operating system patches, load balancing and HTTPS certificates for you.
- You deploy from Visual Studio, a CI pipeline or a zip package.
- Settings and connection strings entered in the portal reach your app as environment variables, overriding `appsettings.json`.
- You can scale out to more instances, and use deployment slots to test a release before swapping it live.

It suits teams that want to run web apps without managing virtual machines.

## Q: Why should an ASP.NET Core app be async all the way instead of calling .Result or .Wait()?
Blocking on async code holds a thread-pool thread while it waits for I/O, and under load the pool runs out of threads, so requests queue and the app slows down or hangs.

```csharp
// Bad: blocks a thread
var user = _repo.GetUserAsync(id).Result;

// Good: frees the thread while waiting
var user = await _repo.GetUserAsync(id);
```

- This problem is called thread-pool starvation.
- Make controller actions, services and repositories `async` and use `await` throughout.

ASP.NET Core has no synchronization context, so classic deadlocks are rarer, but blocking still hurts scalability.

## Q: What are some quick performance tips for ASP.NET Core APIs?
Keep I/O asynchronous, return only the data clients need and cache what rarely changes; these three habits fix most slow APIs.
- Use `AsNoTracking()` and projections with `Select` for read-only EF Core queries.
- Page large lists instead of returning thousands of rows.
- Use `IHttpClientFactory` for outgoing HTTP calls.
- Add output caching and response compression where they fit.

Measure before changing code, using logging of request durations or a profiler, so you fix the real bottleneck rather than guessing.

## Q: Why does my middleware throw when I inject a scoped DbContext into its constructor?
Class-based middleware is created once for the app's lifetime, so a scoped service like `DbContext` cannot be injected into its constructor; inject it into `InvokeAsync` instead.

```csharp
public class AuditMiddleware(RequestDelegate next)
{
    public async Task InvokeAsync(HttpContext context, AppDbContext db)
    {
        await next(context);
        db.AuditLogs.Add(new AuditLog { Path = context.Request.Path });
        await db.SaveChangesAsync();
    }
}
```

- Parameters on `InvokeAsync` are resolved from the request's scope each time.
- Keeping one `DbContext` across requests would also be unsafe, because it is not thread-safe.

## Q: How do I stop work in an API action when the client disconnects?
Add a `CancellationToken` parameter to the action; ASP.NET Core binds it to the request-aborted token, and you pass it to every async call.

```csharp
[HttpGet("report")]
public async Task<IActionResult> GetReport(CancellationToken ct)
{
    var rows = await _db.Sales.Where(s => s.Year == 2025).ToListAsync(ct);
    var summary = await _reportService.BuildAsync(rows, ct);
    return Ok(summary);
}
```

- If the user closes the browser or the client times out, the database query and other work are cancelled.
- This saves CPU and database time on requests nobody will read.

Minimal API handlers get the same behaviour from a `CancellationToken` parameter.

## Q: Why should I use IHttpClientFactory instead of creating a new HttpClient for each request?
Creating and disposing an `HttpClient` per call can exhaust sockets under load, while `IHttpClientFactory` reuses pooled connection handlers and refreshes them so DNS changes are picked up.

```csharp
builder.Services.AddHttpClient<WeatherClient>(c =>
{
    c.BaseAddress = new Uri(builder.Configuration["Weather:BaseUrl"]!);
    c.Timeout = TimeSpan.FromSeconds(10);
});

public class WeatherClient(HttpClient http)
{
    public Task<string> GetAsync(string city) => http.GetStringAsync($"forecast/{city}");
}
```

Typed clients like this keep base address and settings in one place, and you can add resilience handlers for retries and timeouts.

## Q: How do I group related minimal API endpoints with a shared prefix and settings?
Use `MapGroup` to create a route group, then map endpoints on it; the group's prefix, authorization, tags and filters apply to every endpoint inside.

```csharp
var orders = app.MapGroup("/api/orders")
                .RequireAuthorization()
                .WithTags("Orders");

orders.MapGet("/", (AppDb db) => db.Orders.ToListAsync());
orders.MapGet("/{id:int}", async (int id, AppDb db) =>
    await db.Orders.FindAsync(id) is Order o ? Results.Ok(o) : Results.NotFound());
orders.MapPost("/", (Order o) => Results.Created($"/api/orders/{o.Id}", o));
```

Groups can also be nested, and moving them into extension methods keeps `Program.cs` short.

## Q: Two of my controller actions throw AmbiguousMatchException. What causes this and how do I fix it?
Two endpoints match the same URL and HTTP method with equal priority, so routing cannot choose one; make their templates, constraints or methods different.

```csharp
// Both match GET api/users/{something}
[HttpGet("{id}")]   public IActionResult ById(int id) => Ok();
[HttpGet("{name}")] public IActionResult ByName(string name) => Ok();

// Fix: add a constraint or a distinct segment
[HttpGet("{id:int}")]          public IActionResult ById(int id) => Ok();
[HttpGet("by-name/{name}")]    public IActionResult ByName(string name) => Ok();
```

A route constraint makes the integer route more specific, and a literal segment removes the overlap completely.

## Q: Interview question: what happens, step by step, when an HTTP request reaches an ASP.NET Core API?
Kestrel receives the request, builds an `HttpContext`, and passes it through the middleware pipeline, where routing picks an endpoint and the endpoint produces the response.
- Early middleware handles exceptions, HTTPS, static files and forwarded headers.
- Routing matches the URL to an endpoint; authentication and authorization then check the user.
- For a controller, model binding and validation run, then filters and the action; the result is serialized, often as JSON.
- The response travels back through the middleware in reverse order, where logging or compression can act on it.

A dependency injection scope is created per request and disposed at the end.

## Q: What is a fallback authorization policy and why is it useful?
A fallback policy applies to every endpoint that has no authorization metadata, so new endpoints are protected by default instead of accidentally public.

```csharp
builder.Services.AddAuthorizationBuilder()
    .SetFallbackPolicy(new AuthorizationPolicyBuilder()
        .RequireAuthenticatedUser()
        .Build());
```

- Endpoints with `[AllowAnonymous]` or `AllowAnonymous()` still opt out, such as login and health checks.
- It applies to endpoints only; static files served before `UseAuthorization` are still public.

This "secure by default" setup catches the common mistake of forgetting `[Authorize]` on a new controller.

## Q: Scenario: users report the API gets slow every evening and the logs show thread-pool warnings. What do you check first?
Look for blocking calls on async code, such as `.Result`, `.Wait()` or synchronous database and HTTP calls, because they cause thread-pool starvation under peak load.
- Search the code for `.Result`, `.Wait()`, `Thread.Sleep` and sync methods like `ToList()` on EF Core queries in request paths.
- Check for synchronous locks held around I/O.
- Use counters or a profiler to confirm the thread count and queue length rise during the slowdown.

After converting the calls to `await`, the same server usually handles the evening load with fewer threads.
