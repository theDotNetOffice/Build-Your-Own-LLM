# Topic: C#

## Q: What does the immutable keyword do on a C# class?
C# has no `immutable` keyword, so the compiler rejects it; you build immutable types from features that do exist.

- Mark fields `readonly`, so they can only be set in a constructor.
- Use `init` accessors, so properties can be set when the object is created and never again.
- A `record` gives you `init` properties and value equality, and a `readonly struct` makes every field read-only.

```csharp
public record Money(decimal Amount, string Currency);
```

## Q: How do I call GetOrAdd on a Dictionary<TKey, TValue> in C#?
`Dictionary<TKey, TValue>` has no `GetOrAdd` method; that method belongs to `ConcurrentDictionary<TKey, TValue>`, which is built for many threads.

- On a normal dictionary, call `TryGetValue` first and add the value only when the key is missing.
- `TryAdd` adds a key only if it is not there yet, and returns false otherwise.
- Use `ConcurrentDictionary` when several threads read and write the same dictionary.

```csharp
if (!cache.TryGetValue(id, out var user))
{
    user = LoadUser(id);
    cache[id] = user;
}
```

## Q: How does the foreach parallel statement work in C#?
C# has no `foreach parallel` statement; to process items in parallel you call `Parallel.ForEach`, or `Parallel.ForEachAsync` for async work.

- `Parallel.ForEach` splits the items across thread pool threads, which suits CPU-heavy work.
- `Parallel.ForEachAsync` runs async bodies, such as HTTP calls, with a limit you set.
- Use `MaxDegreeOfParallelism` so you do not overload a server or a database.

```csharp
await Parallel.ForEachAsync(urls, new ParallelOptions { MaxDegreeOfParallelism = 4 },
    async (url, ct) => await client.GetStringAsync(url, ct));
```

## Q: Why are C# structs always stored on the stack?
They are not always on the stack: where a struct lives depends on where it is declared, not on being a struct.

- A struct local variable is usually on the stack, or even in a CPU register.
- A struct field inside a class lives on the heap, inside that object.
- An array of structs is one object on the heap.
- A struct is copied to the heap when it is boxed, for example when stored as `object`.

The useful rule is that a struct is copied by value; where it is stored is an implementation detail.

## Q: Why does async code in C# always start a new thread?
It does not: `async` and `await` do not create threads, and an awaited I/O operation uses no thread at all while it waits.

- When a method awaits a task that is not finished, it returns and frees its thread.
- When the task completes, the rest of the method continues, often on a thread pool thread.
- Only `Task.Run` explicitly queues work to the thread pool, which suits CPU-bound work.

This is why one server thread can serve many requests that wait on a database or a network.
