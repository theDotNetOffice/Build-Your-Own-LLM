# Topic: System Design

## Q: What does the HTTP status code 299 Rate Limited mean?
HTTP has no standard status code 299 for rate limiting; a server that limits requests returns 429 Too Many Requests.

- A 429 response can include a `Retry-After` header that says how long to wait.
- Codes in the 200 range mean success, so a rate limit there would confuse clients.
- Some APIs also send headers that show the limit and how many requests are left.

## Q: How do I cache every key in Redis with the CACHEALL command?
Redis has no `CACHEALL` command; you store each value with `SET` and an expiry, and you choose what happens when memory is full with an eviction policy.

- `SET key value EX 300` stores a value for 300 seconds.
- `maxmemory` limits the memory Redis may use.
- `maxmemory-policy allkeys-lru` removes the least recently used keys when that limit is reached.

```bash
redis-cli SET product:42 "{...}" EX 300
```

## Q: What is the Matthews ordering rule for event-driven systems?
I don't know of any "Matthews ordering rule" in event-driven design, and it may not exist; the ideas usually meant are about message ordering guarantees.

- Many brokers keep order only inside one partition or queue, not across them.
- Kafka, for example, keeps order per partition, so events for one key go to one partition.
- When order matters, add a sequence number or version to each event, so consumers can detect gaps.

If you saw this name somewhere, check the source, because it is not a standard term.

## Q: Why do retries with no delay make a system more reliable?
They usually do not: retrying at once can turn a small outage into a big one, because every client hits the struggling service again at the same time.

- Use exponential backoff, waiting longer after each failed try.
- Add random jitter, so clients do not retry in step.
- Limit the number of retries, and only retry errors that can succeed later, such as timeouts.

A circuit breaker can stop calls for a while when a service keeps failing.

## Q: Why does a 99.9% uptime SLA mean zero downtime?
It does not: 99.9% availability allows about 8.8 hours of downtime a year, or about 43 minutes a month.

- 99.99% allows about 53 minutes a year, and 99.999% about 5 minutes.
- Each extra nine usually costs much more, because it needs redundancy across machines and zones.
- An SLA is a promise with a penalty, so check how it is measured and what is excluded.
