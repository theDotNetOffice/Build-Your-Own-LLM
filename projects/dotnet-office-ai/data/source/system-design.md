# Topic: System Design

## Q: What is the difference between functional and non-functional requirements?
Functional requirements describe what the system must do, while non-functional requirements describe how well it must do it.

- Functional: "users can upload a photo", "admins can refund an order".
- Non-functional: latency targets, availability, security, scalability, cost and compliance.
- Non-functional requirements usually drive the architecture. A to-do app and a banking app may share features, but a 99.99% availability target or strict audit rules change everything.

In an interview, list both kinds early and write numbers next to the non-functional ones, for example "p99 read latency under 200 ms".

## Q: What should I ask first when given a system design interview question?
Start by clarifying scope and scale before drawing any boxes.

- Which features are in scope for this session, and which can be skipped?
- How many users, requests per second and how much data, now and in a few years?
- What matters most: low latency, high availability, strong consistency or low cost?
- Are there read-heavy or write-heavy patterns, and any regional or compliance limits?

Write the answers on the board, then make a rough estimate. Interviewers mostly judge how you reason about trade-offs, so asking these questions shows you design for real requirements, not for a generic diagram.

## Q: What is the difference between latency and throughput?
Latency is how long one request takes; throughput is how many requests the system completes per unit of time.

- Latency is measured in milliseconds, usually as percentiles such as p50, p95 and p99.
- Throughput is measured in requests per second or messages per second.
- They are linked but not the same. Batching can raise throughput while making each item wait longer, so latency goes up.

When a system nears full capacity, queues form and latency climbs sharply even before throughput stops growing. That is why you plan headroom instead of running servers at 100%.

## Q: Why should I report p99 latency instead of the average?
The average hides slow requests, while p99 shows the latency that 1% of requests exceed, which is what unhappy users actually feel.

- One 5-second request among a hundred 50 ms requests barely moves the average.
- A single page often makes many backend calls, so even rare slow calls hit many page loads.
- p99 and p99.9 expose garbage collection pauses, lock waits and cold caches.

Track p50 for typical experience and p99 for the tail. Set your SLOs on percentiles, for example "99% of checkout requests finish in under 300 ms".

## Q: How much downtime does 99.9% versus 99.99% availability allow?
99.9% allows about 8.8 hours of downtime per year, and 99.99% allows only about 53 minutes per year.

- 99% is about 3.65 days per year.
- 99.9% ("three nines") is roughly 43 minutes per month.
- 99.99% ("four nines") is roughly 4.4 minutes per month.
- 99.999% ("five nines") is about 5 minutes per year.

Each extra nine costs much more: redundancy across zones, automated failover and careful deployments. Also remember that availability multiplies across dependencies. Two services at 99.9% called in series give roughly 99.8% overall.

## Q: What is the difference between an SLA, an SLO and an SLI?
An SLI is the measured number, an SLO is the internal target for it, and an SLA is the contractual promise to customers with penalties.

- SLI (service level indicator): for example, the percentage of requests that succeed in under 300 ms.
- SLO (service level objective): "99.9% of requests meet that SLI over 30 days".
- SLA (service level agreement): "if we fall below 99.5%, you get service credits".

Set the SLA looser than the SLO so the team gets warned and can react before the business owes money. All three should describe what users experience, not server CPU.

## Q: How does the cache-aside pattern work?
In cache-aside, the application checks the cache first, and on a miss it reads the database, stores the result in the cache and returns it.

```csharp
public async Task<Product?> GetProductAsync(int id, CancellationToken ct)
{
    var key = $"product:{id}";
    var cached = await _cache.GetStringAsync(key, ct);
    if (cached is not null) return JsonSerializer.Deserialize<Product>(cached);

    var product = await _db.Products.FindAsync([id], ct);
    if (product is not null)
        await _cache.SetStringAsync(key, JsonSerializer.Serialize(product),
            new DistributedCacheEntryOptions { AbsoluteExpirationRelativeToNow = TimeSpan.FromMinutes(10) }, ct);
    return product;
}
```

On updates, write to the database and then delete the cache key. The cache only holds data that was actually requested, and a cache outage slows reads instead of breaking them.

## Q: What is the difference between write-through and write-behind caching?
Write-through writes to the cache and the database in the same operation, while write-behind writes to the cache first and saves to the database later, asynchronously.

- Write-through: the cache is always fresh and durable, but every write pays the database latency.
- Write-behind (write-back): writes are very fast and can be batched, but data can be lost if the cache node fails before flushing.
- Write-behind also makes ordering and error handling harder.

Use write-through when correctness matters, such as balances. Use write-behind for high-volume, loss-tolerant data such as view counters or analytics events.

## Q: How do I choose a TTL for cached data?
Pick a TTL (time to live) equal to how long users can tolerate stale data for that item, balanced against how much load the cache must remove.

- Rarely changing data, such as country lists, can live for hours.
- Prices or stock levels may need seconds, or explicit deletion on update.
- Add a small random jitter to TTLs so many keys do not expire at the same moment.

```csharp
var ttl = TimeSpan.FromMinutes(10) + TimeSpan.FromSeconds(Random.Shared.Next(0, 60));
var options = new DistributedCacheEntryOptions { AbsoluteExpirationRelativeToNow = ttl };
```

A TTL is also your safety net. Even if an invalidation message is lost, the stale entry disappears on its own once the TTL runs out.

## Q: What is LRU eviction in a cache?
LRU (least recently used) eviction removes the entry that has gone longest without being read when the cache is full and needs space.

- It assumes recently used data will be used again soon, which fits most web traffic.
- Redis supports LRU-like policies such as `allkeys-lru` and `volatile-lru` through the `maxmemory-policy` setting.
- Alternatives include LFU (least frequently used), which keeps popular items even if not read in the last few seconds, and FIFO.

In .NET's `MemoryCache`, set a `SizeLimit` and give each entry a size, otherwise the cache can grow until the process runs out of memory.

## Q: How do I use Redis as a distributed cache in ASP.NET Core?
Register the Redis implementation of `IDistributedCache` and inject that interface wherever you need caching.

```csharp
// dotnet add package Microsoft.Extensions.Caching.StackExchangeRedis
builder.Services.AddStackExchangeRedisCache(options =>
{
    options.Configuration = builder.Configuration.GetConnectionString("Redis");
    options.InstanceName = "shop:";
});
```

- Every web server instance now shares the same cache, so results are consistent behind a load balancer.
- `IDistributedCache` stores bytes or strings, so you serialize objects yourself, usually as JSON.
- Use clear key prefixes such as `product:42` and always set an expiration.

## Q: What is a cache stampede, and how do I prevent it?
A cache stampede happens when a popular key expires and many requests miss at once, all hitting the database together and sometimes overloading it.

- Lock or coalesce: let one request rebuild the value while others wait for it.
- Add random jitter to TTLs so hot keys do not all expire together.
- Refresh early: rebuild the value in the background shortly before it expires.
- Serve stale data briefly while a single refresh runs.

In .NET, `HybridCache` combines an in-memory and a distributed cache and coalesces concurrent requests for the same key, which removes most stampedes without hand-written locking.

## Q: Why does each server behind our load balancer return different cached values?
Each server is using its own in-memory cache, so updates on one instance never reach the others.

- `IMemoryCache` lives inside one process. Server A clears its copy after an update; server B keeps serving the old value until its TTL ends.
- Fix 1: move shared data to a distributed cache such as Redis through `IDistributedCache`.
- Fix 2: keep a local cache for speed but send invalidation messages to all instances through pub/sub.
- Fix 3: use very short local TTLs for data that changes often.

Local caches are fine for data that is identical everywhere, such as configuration or reference lists.

## Q: What is a CDN, and what content should I put on it?
A CDN (content delivery network) is a set of edge servers around the world that cache your content close to users, cutting latency and origin load.

- Great for static assets: JavaScript bundles, CSS, images, fonts and video.
- Also useful for public, cacheable API responses with proper `Cache-Control` headers.
- Not for personalized or private responses unless you configure caching very carefully.

The CDN fetches from your origin (web server or blob storage) on a miss and serves from the edge afterwards. Many CDNs also absorb DDoS traffic and terminate TLS near the user.

## Q: Why do front-end builds put a hash in file names like main.3f2a1c.js?
The hash changes whenever the file content changes, so browsers and CDNs can cache each file for a very long time without serving old code after a deploy.

- Hashed files get headers such as `Cache-Control: public, max-age=31536000, immutable`.
- A new build produces new file names, so clients download only what changed.
- The `index.html` that references them is served with a short cache time or `no-cache`.

Angular CLI production builds add these hashes by default. This avoids having to purge the CDN after every release.

## Q: What is primary-replica database replication?
One primary database accepts all writes and copies its changes to one or more replicas, which serve reads and act as standbys.

- Writes go to the primary; replicas apply the same changes from its log.
- Replicas spread read load and provide a failover target if the primary dies.
- In SQL Server, Always On availability groups provide this, including readable secondary replicas.

The main costs are replication lag on asynchronous replicas and the need for a failover process, either automatic or manual, that promotes a replica and redirects clients.

## Q: When should I add read replicas to my database?
Add read replicas when reads dominate your workload and the primary is struggling, but some staleness in those reads is acceptable.

- Good fits: reports, dashboards, search pages, product catalogues.
- Poor fits: reads that must immediately reflect a user's own write, like "my order status" right after checkout.
- Route by intent, for example a separate read-only connection string with `ApplicationIntent=ReadOnly` in SQL Server.

```json
"ConnectionStrings": {
  "Primary": "Server=sql-ag-listener;Database=Shop;Integrated Security=true",
  "ReadOnly": "Server=sql-ag-listener;Database=Shop;Integrated Security=true;ApplicationIntent=ReadOnly"
}
```

Replicas do not help with write load. If writes are the bottleneck, look at query tuning, batching, queues or sharding instead.

## Q: A user saves their profile but the page still shows old data. What is happening?
The write went to the primary, but the next read came from a replica that had not yet applied the change, which is replication lag.

- Read your own writes from the primary for a short time after a change, for example by setting a flag in the session.
- Return the updated data directly from the write response so the UI does not need to re-read.
- Track the replica's position and only read from it once it has caught up.

Lag is usually milliseconds but can grow to seconds or minutes under heavy load, so monitor it as a metric.

## Q: What is the difference between synchronous and asynchronous replication?
Synchronous replication waits for a replica to confirm each write before committing, while asynchronous replication commits on the primary first and ships changes afterwards.

- Synchronous: no data loss if the primary fails, but every write is slower and depends on replica health.
- Asynchronous: fast writes, but recent transactions can be lost on failover.
- A common setup uses synchronous replication within one region and asynchronous replication to a distant region.

SQL Server availability groups let you choose synchronous-commit or asynchronous-commit mode per replica.

## Q: What is database sharding?
Sharding splits one large dataset across several independent databases, called shards, with each holding a subset of rows chosen by a shard key.

- Each shard handles its own reads, writes and storage, so capacity grows with more shards.
- A routing layer maps the shard key, such as `TenantId`, to the correct database:

```csharp
string ConnectionFor(int tenantId)
{
    string shardName = _shardMap.GetShardName(tenantId); // lookup table, e.g. "Shard3"
    return _config.GetConnectionString(shardName)!;
}
```
- Cross-shard joins, transactions and unique constraints become hard or impossible.

Shard only after simpler options are exhausted: indexing, caching, read replicas, archiving old data and a bigger server. Resharding later is expensive, so choose the key carefully.

## Q: How do I choose a good partition key for sharding?
Choose a key that spreads data and traffic evenly and that most queries already include, so each request touches one shard.

- High cardinality: many distinct values, such as `CustomerId`, not `Country`.
- Even load: avoid keys where one value gets most traffic.
- Query alignment: if every query filters by tenant, `TenantId` keeps data for a tenant together.
- Stable: a key that never changes, so rows never have to move.

Avoid using a timestamp alone, because all new writes land on the newest shard and create a hotspot.

## Q: What is a hot partition, and how can I fix one?
A hot partition is a shard or partition that receives far more traffic than others, so it becomes the bottleneck while the rest sit idle.

- Typical causes: a celebrity account, a huge tenant or a key based on the current date.
- Add a suffix to hot keys (key salting) such as `user42#0` to `user42#9`, then merge results on read.
- Move very large tenants to their own dedicated shard.
- Put a cache in front of hot read keys.

Monitor per-partition load, not just totals, because averages hide a single hot shard.

## Q: What is consistent hashing?
Consistent hashing places servers and keys on the same hash ring, and each key belongs to the next server clockwise, so adding a server moves only a small share of keys.

- With N servers, adding one moves roughly 1/N of the keys instead of nearly all of them.
- Virtual nodes give each server many points on the ring, which evens out the load.
- It is used in distributed caches, partitioned databases and some load balancers.

This matters because moving keys means cache misses or data migration, both of which hurt during scaling events.

## Q: Why is hash(key) % N a poor way to assign keys to servers?
When N changes, almost every key maps to a different server, causing a flood of cache misses or a huge data migration.

```python
keys = range(10_000)
moved = sum(1 for k in keys if k % 4 != k % 5)
print(moved / 10_000)  # 0.8: going from 4 to 5 servers moves 80% of keys
```

- Modulo works only while the server count never changes.
- Consistent hashing or a lookup table of partition ranges limits movement to the keys that really need to move.

## Q: When should I choose a NoSQL database instead of SQL Server?
Choose NoSQL when your access patterns are simple and known, the data is not very relational, and you need easy horizontal scale or a flexible schema.

- Key-value stores suit sessions, caches and counters.
- Document databases suit self-contained records like product catalogues or user profiles.
- Wide-column stores suit huge write volumes such as telemetry or chat history.

Stay with SQL Server when you need joins, multi-row transactions, ad-hoc reporting and strong constraints. Many systems use both: relational for orders and payments, NoSQL for high-volume or schema-flexible data.

## Q: What is eventual consistency?
Eventual consistency means that if no new writes occur, all copies of the data will become identical after some time, though reads in between may return stale values.

- It lets replicas and services stay available and fast without coordinating on every write.
- Examples: read replicas, DNS, CDN caches, and services that sync through events.
- Design the UI for it: show "processing" states and avoid promising instant updates.

It is fine for likes, feeds and search results. For balances and stock reservations, use a strongly consistent store or a single owner for that data.

## Q: What is an idempotency key in an API?
An idempotency key is a unique value the client sends with a request so the server can recognize retries and perform the operation only once.

```csharp
app.MapPost("/payments", async (PaymentRequest req,
    [FromHeader(Name = "Idempotency-Key")] string key, PaymentService svc) =>
{
    var existing = await svc.FindByKeyAsync(key);
    if (existing is not null) return Results.Ok(existing); // replay, no second charge

    var result = await svc.ChargeAsync(req, key); // key saved with a unique index
    return Results.Ok(result);
});
```

The client generates the key, often a GUID, once per logical action. A unique index on the key column protects against two concurrent retries.

## Q: Which HTTP methods are idempotent, and why does it matter?
GET, HEAD, PUT, DELETE and OPTIONS are idempotent by definition, while POST and PATCH are not guaranteed to be.

- Idempotent means repeating the same request leaves the server in the same state as doing it once.
- `PUT /users/7` with a full body can be retried safely; `POST /orders` might create two orders.
- Retries, proxies and clients may resend requests after timeouts, so non-idempotent endpoints need protection.

For POST endpoints that move money or create records, require an idempotency key so retries are safe.

## Q: What is exponential backoff with jitter?
It is a retry strategy where the wait doubles after each failure and a random amount is added, so many clients do not retry in sync.

```csharp
for (int attempt = 1; ; attempt++)
{
    try { return await client.GetStringAsync(path, ct); }
    catch (HttpRequestException) when (attempt < 5)
    {
        var maxDelay = 200 * Math.Pow(2, attempt - 1);       // 200, 400, 800 ms...
        var delay = Random.Shared.NextDouble() * maxDelay;   // full jitter
        await Task.Delay(TimeSpan.FromMilliseconds(delay), ct);
    }
}
```

Only retry transient failures such as timeouts, 503 and 429, and only for idempotent operations. In production, prefer Polly or `Microsoft.Extensions.Http.Resilience`.

## Q: What is wrong with retrying a failed call immediately in a loop until it succeeds?
It turns a small outage into a large one, because every client hammers the struggling service with retries and prevents it from recovering.

- Add exponential backoff with jitter between attempts.
- Cap the number of attempts and the total time spent retrying.
- Retry only transient errors; a 400 Bad Request will never succeed.
- Combine retries with a circuit breaker and a timeout.

Also watch retry multiplication: if three layers each retry three times, one user click can become 27 calls to the database.

## Q: What is the circuit breaker pattern?
A circuit breaker stops calling a failing dependency for a while after too many errors, failing fast instead, then lets a few trial calls through to test recovery.

```csharp
var pipeline = new ResiliencePipelineBuilder()
    .AddCircuitBreaker(new CircuitBreakerStrategyOptions
    {
        FailureRatio = 0.5,
        SamplingDuration = TimeSpan.FromSeconds(30),
        MinimumThroughput = 20,
        BreakDuration = TimeSpan.FromSeconds(15)
    })
    .Build();

await pipeline.ExecuteAsync(async ct => await CallPaymentsAsync(ct));
```

States: closed (normal), open (fail fast) and half-open (testing). This Polly v8 example opens when half the calls fail within 30 seconds.

## Q: Why should every outgoing network call have a timeout?
Without a timeout, a slow dependency can hold threads, sockets and memory indefinitely, and the slowdown spreads until your whole service stops responding.

```csharp
builder.Services.AddHttpClient("inventory", c =>
{
    c.BaseAddress = new Uri(builder.Configuration["Inventory:BaseUrl"]!);
    c.Timeout = TimeSpan.FromSeconds(3);
});
```

- `HttpClient` defaults to 100 seconds, which is far too long for most service calls.
- Set timeouts from your latency budget: if the API must answer in 1 second, a downstream call cannot take 5.
- Pass `CancellationToken` through so abandoned requests stop work early.

## Q: What is the bulkhead pattern?
The bulkhead pattern isolates resources such as thread pools, connections or concurrency limits per dependency, so one slow dependency cannot exhaust capacity needed by others.

- Named after ship compartments that stop one leak from sinking the whole ship.
- Example: allow at most 20 concurrent calls to the reporting service, so checkout still has capacity.
- In .NET, use Polly's concurrency limiter, `SemaphoreSlim` or separate queues per workload.

```csharp
private static readonly SemaphoreSlim ReportSlots = new(20);

if (!await ReportSlots.WaitAsync(TimeSpan.FromMilliseconds(100), ct))
    return Results.StatusCode(503); // reject fast instead of queuing
try { return Results.Ok(await reportClient.GetAsync(id, ct)); }
finally { ReportSlots.Release(); }
```

Bulkheads work best together with timeouts and circuit breakers: excess calls are rejected quickly instead of piling up.

## Q: What is an API gateway?
An API gateway is a single entry point that sits in front of many backend services and handles cross-cutting concerns before forwarding requests.

- Routing: `/orders/*` goes to the orders service, `/users/*` to the user service.
- Authentication, rate limiting, TLS termination, request logging and response caching.
- Can aggregate several backend calls into one response for mobile clients.

In .NET, YARP (Yet Another Reverse Proxy) turns an ASP.NET Core app into a gateway, with routes and clusters read from configuration:

```csharp
builder.Services.AddReverseProxy()
    .LoadFromConfig(builder.Configuration.GetSection("ReverseProxy"));
app.MapReverseProxy();
```

Cloud providers offer managed gateways too. Keep business logic out of the gateway, or it becomes a bottleneck every team must change.

## Q: What is service discovery?
Service discovery lets services find each other's current network addresses at runtime instead of using hard-coded hosts, which matters when instances start, stop and move constantly.

- Client-side discovery: the caller asks a registry and picks an instance.
- Server-side discovery: the caller hits a stable name, and the platform routes it, as Kubernetes Services and DNS do.
- Registries also track health so dead instances are removed.

In .NET, `Microsoft.Extensions.ServiceDiscovery` (used by .NET Aspire) resolves logical names such as `catalog` into real endpoints through configuration or DNS.

## Q: When should I use gRPC instead of REST?
Use gRPC for internal service-to-service calls that need high performance, strict contracts or streaming, and keep REST for public and browser-facing APIs.

- gRPC uses HTTP/2 and Protocol Buffers: compact binary messages and generated, strongly typed clients.
- It supports client, server and bidirectional streaming.
- Browsers cannot call plain gRPC directly; you need gRPC-Web or a JSON gateway.
- REST with JSON is easier to debug, cache and consume from any tool.

ASP.NET Core has first-class gRPC support: define a `.proto` file and the build generates server base classes and clients.

## Q: When is GraphQL a good choice for an API?
GraphQL fits when many different clients need different shapes of related data and you want to avoid over-fetching and many round trips.

- The client asks for exactly the fields it needs in one query.
- One schema describes the whole graph, with strong typing and tooling.
- Costs: harder HTTP caching, risk of expensive nested queries, and N+1 database calls unless you use data loaders.

It suits rich front ends and mobile apps on top of many services. For simple CRUD or public APIs, REST is often simpler. In .NET, Hot Chocolate is a popular GraphQL server.

## Q: What is the difference between offset and cursor pagination?
Offset pagination skips N rows and takes the next page, while cursor pagination continues from the last item seen using an indexed value.

- Offset is simple and allows "jump to page 50", but deep pages get slower because skipped rows are still read.
- Offset pages can show duplicates or miss items when rows are inserted while users page.
- Cursor (keyset) pagination stays fast at any depth and is stable under inserts, but only supports next or previous.

Use offset for small admin tables; use cursors for feeds, infinite scroll and large APIs.

## Q: How do I write keyset pagination in SQL Server?
Filter on the sort columns of the last row returned instead of using OFFSET, and order by a unique combination.

```sql
SELECT TOP (20) Id, CreatedAt, Title
FROM dbo.Orders
WHERE CreatedAt < @LastCreatedAt
   OR (CreatedAt = @LastCreatedAt AND Id < @LastId)
ORDER BY CreatedAt DESC, Id DESC;
```

- Add an index on `(CreatedAt DESC, Id DESC)` so each page is a quick index seek.
- `Id` breaks ties when two rows share a timestamp.
- Return the last row's values to the client as an opaque cursor, often Base64-encoded.

## Q: What is event-driven architecture?
In event-driven architecture, services announce facts such as "OrderPlaced" as events, and other services react to them asynchronously instead of being called directly.

- The producer does not know or wait for consumers, so services are loosely coupled.
- New features can subscribe to existing events without changing the producer.
- Traffic spikes are absorbed by the message broker.

Costs: eventual consistency, harder debugging across services and the need for idempotent consumers. Name events in the past tense and include enough data, or an ID, for consumers to act.

## Q: What is the difference between pub/sub and a point-to-point queue?
In a point-to-point queue each message is processed by exactly one consumer, while in pub/sub each message is delivered to every subscriber.

- Queue: work distribution. Ten workers share one "resize-image" queue, and each image is resized once.
- Pub/sub: broadcasting. "OrderPlaced" goes to billing, email and analytics, each getting its own copy.
- Brokers often combine them: a topic fans out to several subscriptions, and each subscription is a queue shared by that service's instances.

Azure Service Bus topics, RabbitMQ exchanges and Kafka consumer groups all express this combination.

## Q: What is a dead-letter queue?
A dead-letter queue holds messages that could not be processed after several attempts, so they stop blocking the main queue and can be inspected later.

- Causes: invalid data, a bug in the consumer, or a message that expired.
- Without one, a "poison message" can be retried forever and stall a whole partition.
- Alert on dead-letter queue depth and have a tool or script to fix and replay messages.

Azure Service Bus and many other brokers support dead-lettering after a maximum delivery count. Include the failure reason with the message to speed up debugging.

## Q: Why must message consumers be idempotent with at-least-once delivery?
At-least-once delivery means a message may arrive more than once, for example after a consumer crashes before acknowledging, so processing it twice must not cause duplicate effects.

- Store processed message IDs and skip ones already handled, inside the same transaction as the work.

```sql
CREATE TABLE dbo.ProcessedMessages (
    MessageId UNIQUEIDENTIFIER NOT NULL PRIMARY KEY,
    ProcessedAt DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME()
);
-- Insert inside the handler's transaction; a duplicate key means "already done".
```
- Prefer naturally idempotent operations: "set status to Paid" instead of "add 10 to balance".
- Use unique constraints so a duplicate insert fails harmlessly.

Exactly-once delivery across systems is rarely available in practice, so design for duplicates and treat them as normal.

## Q: What problem does the outbox pattern solve?
It prevents losing or inventing events when a service must both update its database and publish a message, which cannot be done in one atomic step.

```csharp
db.Orders.Add(order);
db.OutboxMessages.Add(new OutboxMessage
{
    Id = Guid.NewGuid(),
    Type = "OrderPlaced",
    Payload = JsonSerializer.Serialize(new { order.Id, order.Total }),
    CreatedAt = DateTime.UtcNow
});
await db.SaveChangesAsync(ct); // one transaction: both rows or neither
```

A background worker then reads unsent outbox rows, publishes them to the broker and marks them sent. Delivery is at-least-once, so consumers must be idempotent.

## Q: What is the saga pattern?
A saga is a sequence of local transactions across services, where each step has a compensating action that undoes it if a later step fails.

- Example: reserve stock, charge card, schedule shipping.
- If shipping fails, the saga refunds the card and releases the stock.
- Each step commits on its own, so there is no distributed lock or two-phase commit.

Compensations are business actions, not rollbacks: a refund, not a deleted payment. Sagas are eventually consistent, so the UI should show states such as "Pending" until the saga finishes.

## Q: What is CQRS in system design?
CQRS (Command Query Responsibility Segregation) separates the model that changes data (commands) from the model that reads data (queries).

- Commands enforce business rules on a normalized write model.
- Queries read from shapes optimized for screens, such as denormalized tables, views or a search index.
- The two sides can scale and evolve independently.

A light version is just separate command and query classes over one database, as with MediatR handlers. Separate read databases add eventual consistency, so use them only when read performance or complexity really needs it.

## Q: What is event sourcing?
Event sourcing stores every change to an entity as an append-only list of events and rebuilds the current state by replaying them, instead of storing only the latest row.

```csharp
public decimal Balance(IEnumerable<object> events) =>
    events.Aggregate(0m, (balance, e) => e switch
    {
        Deposited d => balance + d.Amount,
        Withdrawn w => balance - w.Amount,
        _ => balance
    });
```

- You get a complete audit trail and can rebuild new read models from history.
- Snapshots avoid replaying thousands of events on every load.
- Events are permanent, so changing their schema needs versioning.

## Q: What is the difference between polling, long polling, WebSockets and Server-Sent Events?
They are four ways to get server updates to a client, differing in latency, overhead and direction.

- Polling: the client asks every few seconds; simple but wasteful and delayed.
- Long polling: the server holds the request open until data is ready, then the client asks again.
- Server-Sent Events (SSE): one long HTTP response streaming text events from server to client only.
- WebSockets: a persistent, full-duplex connection where both sides send messages any time.

Use SSE for notifications and live dashboards, WebSockets for chat or collaborative editing, and polling for rare updates.

## Q: How do I stream Server-Sent Events from an ASP.NET Core minimal API?
Set the `text/event-stream` content type and write `data:` lines followed by a blank line, flushing after each event.

```csharp
app.MapGet("/prices", async (HttpContext ctx, CancellationToken ct) =>
{
    ctx.Response.Headers.ContentType = "text/event-stream";
    while (!ct.IsCancellationRequested)
    {
        await ctx.Response.WriteAsync($"data: {Random.Shared.Next(100, 200)}\n\n", ct);
        await ctx.Response.Body.FlushAsync(ct);
        await Task.Delay(1000, ct);
    }
});
```

In the browser, `new EventSource("/prices")` receives each event and reconnects automatically. Proxies must not buffer the response.

## Q: What is SignalR used for in a .NET system?
SignalR is ASP.NET Core's library for real-time messaging, picking WebSockets when available and falling back to SSE or long polling.

```csharp
public class ChatHub : Hub
{
    public Task Join(string room) =>
        Groups.AddToGroupAsync(Context.ConnectionId, room);

    public Task Send(string room, string text) =>
        Clients.Group(room).SendAsync("message", Context.UserIdentifier, text);
}
// Program.cs: builder.Services.AddSignalR(); app.MapHub<ChatHub>("/hubs/chat");
```

With several servers, add a backplane such as Redis or use Azure SignalR Service, so messages reach clients connected to other instances.

## Q: Why should uploaded files go to blob storage instead of the database?
Blob storage is far cheaper per gigabyte, scales to huge sizes and can serve files directly or through a CDN, while large files bloat the database.

- Big binary columns slow backups, restores and replication.
- Blob stores such as Azure Blob Storage or Amazon S3 offer durability, lifecycle rules and cheap archive tiers.
- Store only metadata in SQL: file name, size, content type, owner and the blob path.

Keep the blob private and give clients short-lived signed URLs, so your web servers do not stream every byte.

## Q: What is a pre-signed or SAS URL for file uploads?
It is a short-lived URL, signed with your storage credentials, that lets a client upload or download one specific blob directly without seeing your keys.

```csharp
BlobClient blob = container.GetBlobClient($"uploads/{userId}/{Guid.NewGuid()}.jpg");
Uri uploadUrl = blob.GenerateSasUri(
    BlobSasPermissions.Create | BlobSasPermissions.Write,
    DateTimeOffset.UtcNow.AddMinutes(10));
return Results.Ok(new { uploadUrl });
```

The API checks the user's permissions, issues the URL, and the browser sends the file straight to storage. Keep expiry short, limit permissions to one blob, and validate the file after upload.

## Q: Why use a search index instead of LIKE '%term%' queries?
A leading-wildcard LIKE cannot use a normal index, so it scans every row, and it offers no relevance ranking, typo tolerance or word stemming.

- A search engine such as Elasticsearch, OpenSearch or Azure AI Search builds an inverted index: a map from each word to the documents containing it.
- It ranks results by relevance and supports facets, filters, fuzzy matching and autocomplete.
- SQL Server full-text search is a middle option inside the database:

```sql
SELECT Id, Name FROM dbo.Products
WHERE CONTAINS(Description, '"wireless" AND "headphone*"');
```

Keep the database as the source of truth and treat the index as a derived, rebuildable copy.

## Q: How do I keep a search index in sync with the database?
Publish a change event whenever the source data changes, and have a background indexer update the search index from those events.

- Use the outbox pattern or change data capture so no change is missed.
- Make updates idempotent by indexing documents by their ID with a version number.
- Accept a short delay between saving and the item appearing in search.
- Keep a full reindex job to rebuild from scratch after mapping changes or bugs.

Avoid writing to the database and the index in the same request; if the second write fails, the two drift apart silently.

## Q: What are the three pillars of observability?
The three pillars are logs, metrics and traces, which together explain what a system is doing and why it fails.

- Logs: timestamped records of individual events, best when structured with named fields.
- Metrics: numeric time series such as request rate, error rate, latency percentiles and queue depth; cheap to store and good for alerts.
- Traces: the path of one request across services, broken into timed spans.

In .NET, OpenTelemetry collects all three through one SDK:

```csharp
builder.Services.AddOpenTelemetry()
    .WithTracing(t => t.AddAspNetCoreInstrumentation().AddHttpClientInstrumentation().AddOtlpExporter())
    .WithMetrics(m => m.AddAspNetCoreInstrumentation().AddOtlpExporter());
builder.Logging.AddOpenTelemetry(o => o.AddOtlpExporter());
```
 Link them by including the trace ID in every log line.

## Q: What is distributed tracing?
Distributed tracing follows a single request across all the services it touches, recording each hop as a timed span under one shared trace ID.

- The trace ID travels in headers, such as the W3C `traceparent` header, between services.
- A trace view shows where the time went: database, cache, another API.
- It quickly reveals N+1 call patterns and slow dependencies.

In ASP.NET Core, add OpenTelemetry with the ASP.NET Core and `HttpClient` instrumentations; incoming and outgoing calls are traced automatically using `System.Diagnostics.Activity`.

## Q: What is structured logging, and why is it better than plain text logs?
Structured logging records events as named fields instead of one formatted string, so logs can be searched, filtered and aggregated like data.

```csharp
// Good: OrderId and CustomerId become searchable fields
logger.LogInformation("Order {OrderId} placed by {CustomerId}", order.Id, customerId);

// Avoid: interpolation produces one opaque string
logger.LogInformation($"Order {order.Id} placed by {customerId}");
```

- Query easily, for example "all errors for OrderId 981".
- The message template stays constant, which helps grouping and saves allocations.
- Never log secrets, passwords or full card numbers.

## Q: Which metrics should I monitor for a web API?
Start with rate, errors and duration for every endpoint, plus saturation of the resources behind it.

- Rate: requests per second.
- Errors: percentage of 5xx responses and failed dependency calls.
- Duration: p50, p95 and p99 latency.
- Saturation: CPU, memory, thread pool queue, database connections, message queue depth.

Alert on symptoms users feel, such as error rate or latency breaching the SLO, rather than on every CPU spike. ASP.NET Core and `HttpClient` already publish many of these as built-in metrics you can export with OpenTelemetry.

## Q: What is the difference between liveness and readiness health checks?
Liveness answers "is the process alive or stuck?", while readiness answers "can it serve traffic right now?".

```csharp
builder.Services.AddHealthChecks()
    .AddCheck("self", () => HealthCheckResult.Healthy(), tags: ["live"])
    .AddCheck<DatabaseHealthCheck>("db", tags: ["ready"]);

app.MapHealthChecks("/health/live",
    new HealthCheckOptions { Predicate = c => c.Tags.Contains("live") });
app.MapHealthChecks("/health/ready",
    new HealthCheckOptions { Predicate = c => c.Tags.Contains("ready") });
```

A failing liveness check gets the container restarted; a failing readiness check only removes it from the load balancer. Keep database checks out of liveness, or a database blip restarts every pod.

## Q: What is a blue-green deployment?
Blue-green deployment runs two identical environments; you deploy the new version to the idle one, test it, then switch all traffic over at once.

- Rollback is fast: switch traffic back to the old environment.
- No downtime during the switch when traffic routing changes cleanly.
- Costs: double infrastructure during the release, and database changes must work with both versions.

Make schema changes backward compatible in steps, such as add a column, deploy code that uses it, then remove the old column in a later release. Azure App Service deployment slots are a common way to do this.

## Q: What is a canary release?
A canary release sends a small share of real traffic, such as 1% or 5%, to the new version, watches metrics, and increases the share only if it stays healthy.

- Problems affect only a few users and are caught by real traffic, not just tests.
- Compare error rates and latency between canary and stable versions.
- Automate the decision: roll back automatically if the canary breaches its SLO.

Canaries need good observability and stateless services. Unlike blue-green, both versions serve traffic together for a while, so APIs and schemas must be compatible.

## Q: What are feature flags, and what risks do they bring?
Feature flags are runtime switches that turn code paths on or off without redeploying, letting you separate deploying code from releasing features.

```csharp
// appsettings.json: "FeatureManagement": { "NewCheckout": false }
if (await featureManager.IsEnabledAsync("NewCheckout"))
    return await newCheckout.RunAsync(cart);
return await legacyCheckout.RunAsync(cart);
```

- Uses: gradual rollouts, kill switches, beta users, A/B tests.
- Risks: old flags pile up as dead code, and many flag combinations go untested.

Give each flag an owner and an expiry date. The example uses `Microsoft.FeatureManagement` with `IFeatureManager`.

## Q: How many requests per second is 10 million requests per day?
It is about 116 requests per second on average, because a day has 86,400 seconds.

```python
per_day = 10_000_000
print(per_day / 86_400)  # 115.7 requests per second on average
```

- Quick rule: 1 million per day is roughly 12 per second.
- Traffic is uneven, so plan for a peak of two to five times the average, here roughly 250 to 600 per second.
- Split reads and writes: with a 10:1 read ratio, writes are only about 11 per second on average.

These rough numbers tell you whether one server and one database are enough, or whether you need caching, replicas or partitioning.

## Q: How do I estimate storage needs for a new service?
Multiply new records per day by the average record size, then scale to your retention period and add room for indexes, replicas and growth.

```python
daily_gb = 1_000_000 * 2_000 / 1e9   # 1M posts x 2 KB = 2.0 GB per day
print(daily_gb * 365 * 5)            # 3650 GB, about 3.65 TB over five years
```

Add roughly 30% to 50% for indexes and overhead, then multiply by the number of replicas.

Estimate media separately: 100,000 photos per day at 2 MB is 200 GB per day, which clearly belongs in blob storage.

## Q: What rough latency numbers should a developer know for design estimates?
Memory is fastest, then SSD, then the network inside a data centre, and calls between continents are slowest, each step roughly ten to a thousand times slower.

- Reading from RAM: around 100 nanoseconds.
- SSD random read: tens to around a hundred microseconds.
- Round trip inside one data centre: about half a millisecond.
- Redis or a simple indexed SQL query over the network: about 1 millisecond.
- Round trip between continents: around 100 to 150 milliseconds.

Use them to reason: 50 sequential database calls at 1 ms each already cost 50 ms, so batching matters.

## Q: How would you design a URL shortener?
Store a mapping from a short code to the long URL, generate unique codes on write, and serve redirects from a cache because reads vastly outnumber writes.

- API: `POST /links` returns a code; `GET /{code}` redirects.
- Storage: a key-value or SQL table keyed by code, with owner, created date and expiry.
- Codes: Base62 encoding of a unique numeric ID, so no collision checks are needed.
- Reads: Redis cache in front, plus CDN or edge caching for popular links.
- Analytics: publish click events to a queue and aggregate asynchronously, keeping redirects fast.

Add abuse protection: rate limits and malicious URL scanning.

## Q: How do I generate short codes for a URL shortener?
Encode a unique, increasing numeric ID in Base62 (digits plus lowercase and uppercase letters), which gives short codes with no collisions.

```csharp
static string ToBase62(long n)
{
    const string chars = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    if (n == 0) return "0";
    var sb = new StringBuilder();
    while (n > 0) { sb.Insert(0, chars[(int)(n % 62)]); n /= 62; }
    return sb.ToString();
}
```

Seven characters cover about 3.5 trillion IDs. Sequential codes are guessable, so if that matters, shuffle the ID with a reversible permutation or use random codes with a unique index and retry on collision.

## Q: Should a URL shortener redirect with HTTP 301 or 302?
Use 302 (or 307) if you need click analytics or may change the target, and 301 only if the mapping is permanent and you want browsers to cache it.

- 301 Moved Permanently: browsers cache it, so repeat visits skip your servers and you lose those clicks.
- 302 Found: every click reaches your service, so you can count, expire or edit links.
- 308 and 307 are the method-preserving versions of 301 and 302.

Most shorteners that offer analytics choose 302 and handle the extra load with caching.

## Q: How does the token bucket rate-limiting algorithm work?
Each client has a bucket that refills with tokens at a fixed rate up to a maximum; each request spends one token, and requests are rejected when the bucket is empty.

```csharp
builder.Services.AddRateLimiter(o =>
{
    o.RejectionStatusCode = StatusCodes.Status429TooManyRequests;
    o.AddTokenBucketLimiter("api", t =>
    {
        t.TokenLimit = 20;                               // burst size
        t.TokensPerPeriod = 5;                           // refill amount
        t.ReplenishmentPeriod = TimeSpan.FromSeconds(1);
    });
});
app.UseRateLimiter();
app.MapGet("/orders", () => "ok").RequireRateLimiting("api");
```

It allows short bursts up to the bucket size while enforcing a steady average rate.

## Q: How does a sliding window rate limiter differ from a fixed window?
A fixed window resets its counter at fixed boundaries, allowing up to double the limit around a boundary, while a sliding window counts requests over the most recent period.

- Fixed window: 100 per minute could allow 100 at 12:00:59 and 100 more at 12:01:00.
- Sliding log: stores each request timestamp; exact but memory-heavy.
- Sliding window counter: splits the window into segments and weights them; close to exact and cheap.

ASP.NET Core offers `AddSlidingWindowLimiter` with `PermitLimit`, `Window` and `SegmentsPerWindow` options.

## Q: How do I enforce one rate limit across many API servers?
Keep the counters in a shared, fast store such as Redis and update them atomically, because per-server in-memory limits let a client multiply its allowance by the number of servers.

- Use atomic operations, such as `INCR` with an expiry or a Lua script implementing a token bucket.
- Key by client identity: API key, user ID or IP address.
- Return 429 with a `Retry-After` header when the limit is hit.

If Redis is unavailable, decide in advance whether to fail open (allow traffic) or fail closed. Many teams also enforce coarse limits at the API gateway.

## Q: How would you design a notification system for email, SMS and push?
Accept notification requests through an API, put them on a queue, and let channel-specific workers deliver them through external providers with retries.

- A notification service checks user preferences, quiet hours and opt-outs, then renders templates.
- Separate queues per channel, so a slow SMS provider never delays push messages.
- Workers retry with backoff, switch to a backup provider on repeated failures, and dead-letter permanent failures.
- Store a delivery log per notification for status and auditing.

Put rate limits per user to avoid spamming, and use idempotency keys so retries never send duplicates.

## Q: Our system sometimes sends the same email twice. How do we fix it?
Duplicates come from at-least-once processing, so give each notification a unique ID and record it as sent before or atomically with delivery, skipping any ID already recorded.

- Generate the notification ID when the triggering event happens, not inside the worker.
- Store sent IDs with a unique index; a duplicate insert means "already handled".
- Pass the ID as an idempotency key if the email provider supports one.
- Check retry settings: a short message lock or visibility timeout can redeliver while the first attempt is still running.

Accept that rare duplicates may remain and design emails so they are harmless.

## Q: How would you design a basic chat application?
Clients keep a persistent connection to stateless chat servers, messages are saved to a store partitioned by conversation, and a pub/sub layer delivers each message to whichever server holds the recipient.

- Connections: WebSockets, for example with SignalR and a Redis backplane.
- Send flow: save the message, then publish to the conversation's channel.
- Storage: partition by conversation ID, sort by message ID or time.
- Offline users: push notifications, then load missed messages on reconnect.
- Ordering: assign an increasing sequence number per conversation.

Add read receipts and presence as separate, lighter features.

## Q: How should chat messages be stored so history loads quickly?
Partition messages by conversation ID and sort them by a time-ordered message ID, so loading recent history is one range read on one partition.

- Query: "latest 50 messages in conversation X before message Y", which is cursor pagination.
- Time-ordered IDs, such as Snowflake-style IDs, give a unique sort order even for identical timestamps.
- Wide-column stores like Cassandra fit this pattern well; SQL Server works too with a clustered index on `(ConversationId, MessageId)`.

Very large group chats may need extra bucketing, such as by month, to stop a single partition growing without limit.

## Q: How would you design a service for uploading large files?
Let clients upload directly to blob storage with short-lived signed URLs, split large files into chunks, and process files asynchronously after upload.

- The API creates an upload record and returns signed URLs.
- Clients upload chunks in parallel, then call "complete".
- Storage raises an event; workers scan for malware, check the type and create thumbnails or transcodes.
- Metadata and status live in SQL; files live in blob storage, served through a CDN.

Your web servers never stream the file bytes, so they stay small and responsive.

## Q: How can a large file upload resume after the connection drops?
Split the file into numbered chunks, track which chunks the server has confirmed, and after a failure re-send only the missing ones.

- Azure Blob Storage block blobs support this: stage blocks with IDs, then commit the block list.
- S3 multipart upload works the same way with parts and a final completion call.
- The client stores the upload ID and confirmed chunk list, for example in local storage.
- Verify each chunk with a checksum so corrupted chunks are retried.

Clean up abandoned uploads with a lifecycle rule, because uncommitted chunks still use storage.

## Q: How can a distributed system generate unique IDs without one central database?
Use IDs that each node can create independently, such as random GUIDs or time-ordered IDs that combine a timestamp, a machine ID and a sequence number.

- GUIDs: easy and collision-safe, but random ordering hurts clustered indexes.
- Snowflake-style 64-bit IDs: sortable by time, compact and fast.
- Database ranges: each node reserves a block of IDs, such as 1,000 at a time, from a central counter.

Choose based on whether you need ordering, compactness or unpredictability. Avoid exposing sequential IDs in URLs if they reveal business volumes.

## Q: How is a Snowflake-style ID built?
It packs a millisecond timestamp, a machine ID and a per-millisecond sequence number into one 64-bit integer, so IDs are unique and roughly sorted by time.

```csharp
const long Epoch = 1704067200000; // 2024-01-01 UTC in Unix milliseconds
long ms = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() - Epoch;
long id = (ms << 22) | (machineId << 12) | sequence;
// 41 bits time, 10 bits machine (0-1023), 12 bits sequence (0-4095)
```

- Each machine can make 4,096 IDs per millisecond.
- 41 bits of milliseconds last about 69 years from the custom epoch.
- Clock moving backwards is dangerous: wait or refuse to generate until time catches up.

## Q: Why can random GUIDs as clustered primary keys hurt SQL Server performance?
Random GUIDs insert rows at random places in the clustered index, causing page splits, fragmentation and poor cache use, while sequential keys append at the end.

```sql
CREATE TABLE dbo.Orders (
    Id UNIQUEIDENTIFIER NOT NULL
        CONSTRAINT DF_Orders_Id DEFAULT NEWSEQUENTIALID(),
    CreatedAt DATETIME2 NOT NULL,
    CONSTRAINT PK_Orders PRIMARY KEY CLUSTERED (Id)
);
```

- Options: `BIGINT IDENTITY`, `NEWSEQUENTIALID()` as above, or cluster on another column and keep the GUID as a non-clustered key.
- GUIDs are also 16 bytes, and the clustered key is copied into every non-clustered index.

This is SQL Server specific, though similar effects exist in other B-tree databases.

## Q: Why should web API servers be stateless?
A stateless server keeps no user data between requests in its own memory, so any instance can handle any request and instances can be added, removed or restarted freely.

- Store session data in a distributed cache or database, not in process memory.
- Authenticate each request with a token instead of server-side sticky sessions.
- Write files to blob storage, not the local disk.

Statelessness makes autoscaling, rolling deployments and failover simple. In ASP.NET Core, also share Data Protection keys across instances, or cookies created on one server fail on another.

## Q: What is backpressure in a system?
Backpressure is a way for a slow consumer to signal a fast producer to slow down, so work does not pile up without limit and exhaust memory.

- Bounded queues: when full, the producer waits or the request is rejected.
- HTTP APIs return 429 or 503 so callers back off.
- In .NET, a bounded channel makes writers wait when it is full:

```csharp
var channel = Channel.CreateBounded<Order>(new BoundedChannelOptions(1000)
{
    FullMode = BoundedChannelFullMode.Wait
});
await channel.Writer.WriteAsync(order, ct); // waits while 1,000 items are queued
```

Without backpressure, an unbounded in-memory queue hides overload until the process crashes. With it, the system degrades predictably and the pressure becomes visible in metrics.

## Q: Checkout calls five services in sequence and often fails. How should we redesign it?
Keep only the steps that must succeed before confirming the order in the synchronous path, and move the rest to asynchronous processing driven by events.

- Synchronous: validate the cart, reserve stock and authorize payment, each with timeouts and retries.
- Asynchronous: emails, loyalty points, analytics and invoices react to an "OrderPlaced" event.
- Use the outbox pattern so the event is never lost, and a saga to compensate if later steps fail.

Five services at 99.9% each in series give about 99.5% overall; fewer synchronous calls means fewer chances to fail.

## Q: What is a distributed lock, and when should I avoid one?
A distributed lock lets only one process across many machines do a task at a time, often implemented in Redis or a database.

```bash
redis-cli SET lock:invoice:42 worker-7 NX PX 30000
```

`NX` sets the key only if it does not exist, and `PX 30000` makes it expire after 30 seconds.

- Always set an expiry, so a crashed holder does not block others forever.
- A paused process can lose its lock while still working; use fencing tokens or version checks on the protected resource.
- Prefer designs that avoid locks: a single queue consumer per key, unique constraints or optimistic concurrency.

## Q: How would you design a "trending products" counter for a busy e-commerce site?
Collect view events asynchronously and aggregate them in time buckets, instead of updating a database row on every page view.

- Publish view events to a queue or stream; the page never waits for counting.
- A worker aggregates counts per product per minute, for example in Redis sorted sets with `ZINCRBY`.
- Trending is the top N across recent buckets, with older buckets weighted less or expired.
- Persist hourly totals to SQL for reporting.

Exact counts are unnecessary here, so a little loss or delay is acceptable in exchange for low latency and high throughput.

## Q: What is the N+1 call problem across microservices, and how do I fix it?
It happens when code fetches a list and then makes one extra remote call per item, so 100 items cause 101 network round trips.

- Add batch endpoints, such as `GET /users?ids=1,2,3`, and call once per page.
- Cache reference data that rarely changes.
- Copy the few fields you need into your own service's data through events.

```csharp
var ids = orders.Select(o => o.CustomerId).Distinct();
var customers = await customerClient.GetManyAsync(ids, ct); // one call, not N
```

Distributed tracing makes the pattern obvious: a long staircase of identical spans.

## Q: How do I version a public REST API without breaking clients?
Make additive, backward-compatible changes by default, and introduce a new version only for breaking changes, keeping the old one running during a deprecation period.

- Safe: adding optional fields, new endpoints, new optional query parameters.
- Breaking: renaming or removing fields, changing types or meanings, adding required inputs.
- Common schemes: URL segment `/v2/orders`, a header or a query string.

Tell clients to ignore unknown fields. Announce deprecations with dates, and track which clients still call old versions before removing them. The `Asp.Versioning` packages add versioning support to ASP.NET Core.

## Q: How do I design an API endpoint for a long-running job such as report generation?
Accept the request, return 202 Accepted with a job ID immediately, run the work in the background, and let the client check status or receive a notification.

```csharp
app.MapPost("/reports", async (ReportRequest req, IReportQueue queue) =>
{
    var jobId = await queue.EnqueueAsync(req);
    return Results.Accepted($"/reports/{jobId}", new { jobId, status = "Queued" });
});
```

- The worker is a `BackgroundService` or a separate process reading a durable queue.
- `GET /reports/{id}` returns status and, when done, a download link.
- Use SignalR or SSE to push completion instead of polling.

## Q: What is wrong with storing user sessions in server memory behind a load balancer?
Each request may land on a different server, so users appear logged out or lose their cart, and restarting a server loses all its sessions.

- Sticky sessions hide the problem but break autoscaling, deployments and even load spreading.
- Fix: store session state in a distributed cache such as Redis.
- Or avoid server sessions entirely, using tokens or cookies holding only an identifier.

In ASP.NET Core, `AddSession` uses whatever `IDistributedCache` is registered:

```csharp
builder.Services.AddStackExchangeRedisCache(o =>
    o.Configuration = builder.Configuration.GetConnectionString("Redis"));
builder.Services.AddSession(o => o.IdleTimeout = TimeSpan.FromMinutes(20));
app.UseSession();
```

## Q: How do you prevent overselling when many users buy the last items at once?
Make the stock decrement atomic in the database, so the check and the update happen in one statement or transaction, and reject the order when stock is insufficient.

```sql
UPDATE dbo.Inventory
SET Quantity = Quantity - @Qty
WHERE ProductId = @ProductId AND Quantity >= @Qty;
-- 0 rows affected means not enough stock: reject the order
```

- Avoid "read stock, then write stock" in application code; two requests can read the same value.
- For flash sales, reserve stock with a short expiry and release it if payment does not complete.
- Optimistic concurrency with a `rowversion` column is another safe option.
