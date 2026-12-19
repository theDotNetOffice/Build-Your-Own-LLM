# Topic: C#

## Q: What does the default keyword return for different types in C#?
The `default` keyword returns the zero value of a type: `null` for reference types, `0` for numbers, `false` for `bool`, and a struct with every field set to its own default.

- `default(int)` is `0`, `default(string)` is `null`, `default(DateTime)` is `0001-01-01 00:00:00`.
- The short `default` literal lets the compiler infer the type from context.
- It is handy in generic code, where you do not know whether `T` is a class or a struct.

## Q: What are generics in C# and why are they useful?
Generics let you write a class, interface or method once with a type parameter such as `T`, and reuse it for many types while keeping full compile-time type safety.

- `List<int>` and `List<string>` share one definition but each only accepts its own type.
- You avoid casting from `object`, so mistakes show up at compile time instead of at runtime.
- For value types, generics avoid boxing (wrapping a value in a heap object), which saves memory and time.

## Q: What generic constraints can you put on a type parameter in C#?
Constraints, written with `where`, limit which types can replace `T` so that your code can safely use members those types are guaranteed to have.

- `where T : class` or `where T : struct` require a reference type or a non-nullable value type.
- `where T : new()` requires a public parameterless constructor, so you can write `new T()`.
- `where T : SomeBase` or `where T : ISomeInterface` let you call that base class or interface's members.
- `notnull` and `unmanaged` are also available, and you can combine several constraints, for example `where T : class, IDisposable, new()`.

## Q: Write a generic method that returns the larger of two values.
Constrain `T` to `IComparable<T>` so the method can call `CompareTo`, which works for numbers, strings, dates and your own comparable types.

```csharp
public static T Larger<T>(T a, T b) where T : IComparable<T>
    => a.CompareTo(b) >= 0 ? a : b;

Console.WriteLine(Larger(3, 9));          // 9
Console.WriteLine(Larger("apple", "pear")); // pear
```

`CompareTo` returns a negative number, zero or a positive number when `a` is smaller, equal or larger than `b`. Without the constraint, the compiler would not let you call `CompareTo` on an unknown `T`.

## Q: What is the difference between var and dynamic in C#?
`var` asks the compiler to infer a fixed static type at compile time, while `dynamic` skips compile-time checks and resolves members at runtime.

- `var x = 5;` makes `x` an `int` forever; the compiler still catches type errors.
- `dynamic d = 5; d.Foo();` compiles, but throws a `RuntimeBinderException` when it runs.
- `dynamic` is slower and loses IntelliSense, so use it only for things like COM interop or loosely shaped data. Use `var` freely when the type is obvious from the right-hand side.

## Q: Why can an IEnumerable<string> be assigned to an IEnumerable<object> but a List<string> cannot become a List<object>?
`IEnumerable<T>` is covariant (declared `IEnumerable<out T>`), so it only hands items out, while `List<T>` is invariant because it also accepts items in.

- If `List<string>` could become `List<object>`, someone could add an `int` to a list of strings. The compiler blocks that.
- `out` on a type parameter means "only returned", which makes the conversion safe.
- `in` (contravariance) is the reverse, used by types like `Action<in T>`.
- Variance works only for reference types, so `IEnumerable<int>` cannot become `IEnumerable<object>`.

## Q: What is a nullable value type like int? in C#?
A nullable value type, written `int?` (short for `Nullable<int>`), can hold either a normal value or `null`, which is useful for "no value yet" cases like optional database columns.

- `HasValue` tells you whether a value is present; `Value` returns it.
- `GetValueOrDefault()` returns the value or the type's default without throwing.
- Arithmetic with `null` gives `null`: `int? x = null; var y = x + 1;` leaves `y` as `null`.

## Q: What do the ?? and ??= operators do in C#?
`??` returns the left operand if it is not null, otherwise the right operand; `??=` assigns the right operand to a variable only when that variable is currently null.

- They work with nullable value types and reference types.
- The right side is only evaluated when needed, so `x ?? ExpensiveCall()` skips the call when `x` has a value.
- `??=` is a neat way to lazily create something once.

## Q: What does the ?. null-conditional operator do?
The `?.` operator accesses a member only if the object on its left is not null; if it is null, the whole expression returns `null` instead of throwing `NullReferenceException`.

- `customer?.Address?.City` stops at the first null in the chain.
- If the member returns a value type, the result becomes nullable, so `list?.Count` is an `int?`.
- `?[]` does the same for indexers, for example `array?[0]`.
- Combine it with `??` to supply a fallback.

## Q: What is wrong with calling .Value on a nullable int without checking it first?
If the nullable has no value, `.Value` throws `InvalidOperationException`, so code like `int total = discount.Value;` crashes whenever `discount` is null.

Fix it by checking first or by choosing a fallback:

```csharp
int? discount = GetDiscount();

// Option 1: check
if (discount.HasValue) Apply(discount.Value);

// Option 2: fallback value
int total = discount ?? 0;

// Option 3: pattern matching
if (discount is int d) Apply(d);
```

The pattern `discount is int d` tests and unwraps in one step, which keeps the code short and safe.

## Q: What is pattern matching in C#?
Pattern matching lets you test a value against a shape, such as a type, a constant, a range or property values, and extract parts of it in the same expression.

- It works with `is`, in `switch` statements and in switch expressions.
- Type patterns test and cast at once: `if (shape is Circle c)`.
- Other patterns include constant (`is 0`), relational (`is > 10`), property (`is { Age: >= 18 }`) and list patterns (`is [1, ..]`).
- It replaces long chains of `if` checks and manual casts with clearer code.

## Q: How do you use a property pattern in C#?
A property pattern checks an object's properties inside braces, for example `order is { Status: "Paid", Total: > 100 }`, and it also fails safely when the object is null.

- You can nest patterns: `{ Address: { Country: "IN" } }` or the shorter `{ Address.Country: "IN" }`.
- You can capture values with `var` inside the pattern.
- It works in `if` statements and switch expressions.

```csharp
public record Order(string Status, decimal Total);

string Describe(Order o) => o switch
{
    { Status: "Paid", Total: > 1000 } => "Big paid order",
    { Status: "Paid" }                => "Paid order",
    _                                 => "Not paid yet"
};
```

## Q: What is the difference between "is null" and "== null" in C#?
`x is null` always checks for a real null reference, while `x == null` calls the type's `==` operator, which a class can overload to behave differently.

- With overloaded operators, `== null` may give surprising results, while `is null` cannot be changed.
- `is not null` is the readable negative form.
- For most everyday types both give the same answer, but `is null` is the safer habit, especially in generic code.

## Q: How do relational and logical patterns like and, or, not work in C#?
Relational patterns compare with `<`, `>`, `<=` or `>=`, and logical patterns combine patterns with `and`, `or` and `not`, so you can express ranges without repeating the variable.

- `score is >= 50 and < 75` reads like plain English.
- `c is 'a' or 'e' or 'i' or 'o' or 'u'` tests several constants.
- `not` negates a pattern: `obj is not string`.

```csharp
string Grade(int score) => score switch
{
    >= 90         => "A",
    >= 75 and < 90 => "B",
    >= 50 and < 75 => "C",
    _             => "F"
};
```

## Q: What is a list pattern in C#?
A list pattern matches an array or list by its elements, in brackets, such as `[1, 2, 3]`, and uses `..` (the slice pattern) to mean "any number of elements here".

- `[]` matches an empty sequence.
- `[var first, ..]` captures the first element.
- `[.., var last]` captures the last element.
- It works with arrays, `List<T>` and other types that have a count and an indexer.

```csharp
string Describe(int[] n) => n switch
{
    []                => "empty",
    [var x]           => $"one item: {x}",
    [var a, .., var z] => $"from {a} to {z}"
};
```

## Q: What is a switch expression and how does it differ from a switch statement?
A switch expression is a compact form that produces a value from patterns using `=>` arms, while a switch statement runs blocks of code with `case` labels and `break`.

- A switch expression is an expression, so you can assign it, return it or use it in a lambda.
- There is no `break` and no fall-through; each arm is one expression.
- `_` is the discard arm that catches everything else.
- Use a switch statement when each case needs several statements.

## Q: Write a switch expression that maps an HTTP status code to a short message.
Use constant and relational patterns, with a discard arm `_` at the end so every input is handled.

```csharp
static string StatusText(int code) => code switch
{
    200 => "OK",
    201 => "Created",
    404 => "Not Found",
    >= 400 and < 500 => "Client error",
    >= 500 => "Server error",
    _ => "Other"
};

Console.WriteLine(StatusText(404)); // Not Found
```

Arms are checked from top to bottom, so put specific codes like `404` before the wider `>= 400 and < 500` range. The compiler warns if a later arm can never be reached.

## Q: What happens at runtime if no arm of a switch expression matches?
The runtime throws a `SwitchExpressionException`, and the compiler usually warns you earlier that the switch expression is not exhaustive (it does not cover every possible input).

- This often happens with enums, because an enum variable can hold any integer, not just the named values.
- Add a discard arm `_ => ...` to handle the rest, or throw a clear exception yourself.

## Q: When should I choose a record over a regular class for a type?
Choose a record when the type is mainly data that is compared by its values, such as DTOs, messages, events or value objects; choose a class when the object has identity and changing behaviour.

- Records give value-based `Equals`, `GetHashCode`, a readable `ToString` and `with` copying for free.
- Two records with the same values are equal; two class instances are equal only if they are the same object (unless you override equality).
- Entities tracked by an ORM, services and objects with lots of mutable state usually fit better as classes.

## Q: What does the with expression do on a record?
A `with` expression creates a copy of a record with some properties changed, leaving the original untouched, which is called non-destructive mutation.

- It is a shallow copy: reference-type properties still point to the same objects.
- It also works with structs and anonymous types.
- It only sets properties that have `set` or `init` accessors.

```csharp
public record Person(string Name, int Age);

var p1 = new Person("Asha", 30);
var p2 = p1 with { Age = 31 };

Console.WriteLine(p1); // Person { Name = Asha, Age = 30 }
Console.WriteLine(p2); // Person { Name = Asha, Age = 31 }
```

## Q: What is the difference between a field and a property in C#?
A field is a variable stored directly in the object, while a property exposes data through `get` and `set` accessors that can add logic, validation or different access levels.

- Public data should normally be a property, so you can add checks later without breaking callers.
- An auto-implemented property like `public string Name { get; set; }` makes the compiler create a hidden backing field for you.
- Properties work with data binding, serializers and interfaces; fields do not take part in interfaces.

## Q: What does the init accessor do on a C# property?
An `init` accessor lets a property be set only during object creation, in a constructor or object initializer, and makes it read-only afterwards.

- It gives you the nice object-initializer syntax and still keeps the object immutable.
- Trying to set it later is a compile-time error.
- Records use `init` for their positional properties.

## Q: What does the required modifier do on a property?
The `required` modifier forces callers to set that property in an object initializer, and the compiler reports an error if they forget.

- It pairs well with `init` to build immutable objects that are always complete.
- A constructor marked `[SetsRequiredMembers]` tells the compiler it sets them itself.
- It is a compile-time check, not a runtime validation of the value, so `Name = ""` is still allowed.

```csharp
public class User
{
    public required string Email { get; init; }
    public string? Nickname { get; init; }
}

var u = new User { Email = "ana@example.com" };  // OK
// var bad = new User();                  // compile error
```

## Q: What is an expression-bodied member in C#?
An expression-bodied member uses `=>` followed by a single expression instead of a block with braces and `return`, which makes short methods and properties much shorter.

- It works for methods, read-only properties, constructors, indexers and property accessors.
- Use it when the body is one simple expression; use a normal block when the logic grows.

For example, `public double Area => Math.PI * Radius * Radius;` is recalculated on every read, unlike a property initializer such as `{ get; } = 5`, which runs only once.

## Q: What is an interface in C#?
An interface is a contract that lists members, such as methods and properties, that a class or struct promises to implement, without saying how.

- A class can implement many interfaces but inherit from only one base class.
- Code that depends on an interface, like `IEmailSender`, can work with any implementation, which makes swapping and unit testing easy.
- By convention, interface names start with `I`.

## Q: What are default interface methods in C#?
Default interface methods let an interface provide a method body, so you can add new members to an interface without breaking classes that already implement it.

- The implementing class does not inherit the default as a public member; you call it through the interface type.
- A class can still provide its own version, which then replaces the default.
- They need a modern runtime, so they do not work on the old .NET Framework.

```csharp
public interface ILogger
{
    void Log(string message);
    void LogError(string message) => Log("ERROR: " + message);
}
public class ConsoleLogger : ILogger
{
    public void Log(string message) => Console.WriteLine(message);
}
ILogger log = new ConsoleLogger();
log.LogError("Disk full");
```

## Q: What is explicit interface implementation and when do you need it?
Explicit interface implementation writes a member as `InterfaceName.Member`, so it is callable only through that interface, which is useful when two interfaces have members with the same name.

- It also hides members you do not want on the class's public surface.
- The member has no access modifier; you reach it by casting to the interface.

```csharp
public interface IPrinter { void Print(); }
public interface IExporter { void Print(); }

public class Report : IPrinter, IExporter
{
    void IPrinter.Print()  => Console.WriteLine("To paper");
    void IExporter.Print() => Console.WriteLine("To PDF");
}

var r = new Report();
((IExporter)r).Print();  // To PDF
```

## Q: What is the difference between an abstract class and an interface in C#?
An abstract class is a partial base class that can hold state, constructors and shared code, while an interface is a contract a type can implement alongside many others.

- A class inherits only one abstract class but can implement many interfaces.
- Abstract classes can have fields and constructors; interfaces cannot have instance fields.
- Use an abstract class for closely related types that share real code, like `Shape` with common logic.
- Use an interface for a capability many unrelated types can have, like `IComparable` or `IDisposable`.

## Q: When should you mark a method abstract versus virtual?
Mark a method `abstract` when every derived class must supply its own body, and `virtual` when the base class has a sensible default that derived classes may optionally override.

- An `abstract` method has no body and can only live in an `abstract` class.
- A `virtual` method has a body and works as is if nobody overrides it.
- Both are overridden with the `override` keyword.

## Q: What is polymorphism in C#?
Polymorphism means one call, such as `shape.Area()`, runs different code depending on the real type of the object at runtime, not the declared type of the variable.

- In C# it works through `virtual`, `abstract` and `override` methods, and through interfaces.
- Calling code can treat many types the same way, for example a list of `Shape` objects.
- Adding a new type does not require changing the calling code.

## Q: What is the difference between override and new on a C# method?
`override` replaces a `virtual` base method for all callers, while `new` hides the base method, so the version that runs depends on the variable's declared type.

- With `override`, `Base b = new Derived(); b.Show();` calls the derived version.
- With `new`, the same call runs the base version, which surprises many people.
- Prefer `override`; use `new` only when you deliberately need to hide an inherited member you cannot change.

```csharp
class Base { public virtual void A() => Console.WriteLine("Base A");
             public void B() => Console.WriteLine("Base B"); }
class Derived : Base { public override void A() => Console.WriteLine("Derived A");
                       public new void B() => Console.WriteLine("Derived B"); }

Base x = new Derived();
x.A(); // Derived A
x.B(); // Base B
```

## Q: How do you call a base class constructor from a derived class in C#?
Add `: base(arguments)` after the derived constructor's parameter list; the base constructor runs first, then the derived constructor's body.

- If you leave it out, C# calls the base class's parameterless constructor, and you get a compile error if there is none.
- `: this(...)` is the related syntax for calling another constructor in the same class.

## Q: What does the sealed keyword do in C#?
`sealed` on a class stops any other class from inheriting from it, and `sealed` on an `override` method stops further overriding in deeper subclasses.

- It makes your design intent clear: this type is not meant to be extended.
- The runtime can sometimes call methods on sealed types faster, because it knows no subclass can override them.
- `string` is a well-known sealed class.

Many teams seal classes by default and unseal only when inheritance is really needed.

## Q: What is a delegate in C#?
A delegate is a type-safe reference to a method, so you can store a method in a variable, pass it as an argument and call it later.

- The delegate type defines the method signature: parameter types and return type.
- Delegates are the basis of events, callbacks and lambdas.
- A delegate can hold several methods (multicast), and invoking it calls them in order.

```csharp
public delegate int MathOp(int a, int b);

int Add(int a, int b) => a + b;

MathOp op = Add;
Console.WriteLine(op(2, 3));   // 5

op = (a, b) => a * b;          // a lambda works too
Console.WriteLine(op(2, 3));   // 6
```

In modern code you usually use the built-in `Func` and `Action` types instead of declaring your own.

## Q: What is the difference between Func and Action in C#?
`Func` is a built-in delegate type that returns a value, while `Action` is one that returns nothing (`void`).

- In `Func<int, int, string>`, the last type argument is the return type; the others are parameters.
- `Action<string>` takes one string and returns nothing.
- `Predicate<T>` is a related type that returns `bool`, though `Func<T, bool>` is more common, for example in LINQ.

## Q: What is an event in C# and how does it differ from a public delegate field?
An event is a delegate member that outside code can only subscribe to (`+=`) or unsubscribe from (`-=`), while only the declaring class can raise it.

- With a public delegate field, any caller could invoke it or overwrite all handlers with `=`; an event blocks both.
- Events usually use `EventHandler` or `EventHandler<T>`, with a `sender` and event arguments.
- This is the publisher-subscriber pattern used throughout UI and library code.

## Q: How do you raise an event safely in C#?
Use `MyEvent?.Invoke(this, args)`, which reads the delegate once and calls it only if at least one handler is subscribed, avoiding a `NullReferenceException`.

- An event with no subscribers is `null`, so calling it directly crashes.
- The old pattern was to copy the event into a local variable and check for null; `?.Invoke` does the same thing in one line.
- A common convention is a protected virtual `OnSomething` method that raises the event, so subclasses can hook in.

## Q: Why can event handlers cause memory leaks in C#?
The event publisher holds a reference to every subscriber, so a short-lived subscriber attached to a long-lived publisher cannot be garbage collected until it unsubscribes.

- A common case: a window or page subscribes to a static or app-wide event and never unsubscribes.
- Fix it by calling `-=` when the subscriber is done, for example in `Dispose`.
- Lambdas are hard to unsubscribe unless you keep them in a variable.

## Q: What is a lambda expression in C#?
A lambda expression is a short anonymous function written with `=>`, such as `x => x * 2`, that you can store in a delegate or pass to methods like LINQ operators.

- Parameters go on the left of `=>`, and an expression or a block goes on the right.
- Parameter types are usually inferred from where the lambda is used.
- Lambdas can capture variables from the surrounding code, which is called a closure.

## Q: Why does a lambda that captures a for loop variable print the same value every time?
A lambda captures the variable itself, not its value, and a `for` loop uses one variable for all iterations, so every lambda sees its final value.

```csharp
var actions = new List<Action>();
for (int i = 0; i < 3; i++)
    actions.Add(() => Console.WriteLine(i));
actions.ForEach(a => a());   // prints 3, 3, 3
```

Fix it by copying into a new local variable inside the loop:

```csharp
for (int i = 0; i < 3; i++)
{
    int copy = i;
    actions.Add(() => Console.WriteLine(copy)); // 0, 1, 2
}
```

A `foreach` loop does not have this problem in modern C#, because it creates a fresh variable for each iteration.

## Q: What is an extension method and how do you write one?
An extension method adds a method you can call on an existing type, as if it were an instance method, without changing or inheriting from that type.

- Write it as a `static` method in a non-generic, non-nested `static` class.
- Put `this` before the first parameter to name the type being extended.
- The calling code needs a `using` for the namespace that holds the class.

```csharp
public static class StringExtensions
{
    public static bool IsBlank(this string? s) =>
        string.IsNullOrWhiteSpace(s);

    public static string Truncate(this string s, int max) =>
        s.Length <= max ? s : s[..max] + "...";
}

Console.WriteLine("Hello world".Truncate(5)); // Hello...
```

## Q: What are the limits of extension methods in C#?
Extension methods are only static helper methods with nicer call syntax, so they cannot access private members, add state, or override existing behaviour.

- If the type already has an instance method with the same signature, the instance method always wins.
- They cannot add fields; anything they need must come from the object's public members or parameters.
- They are resolved at compile time from the static type, so they are not polymorphic.
- They can be called on a `null` reference without an immediate exception, so check for null inside when that matters.

## Q: What is the difference between Select and SelectMany in LINQ?
`Select` maps each item to exactly one result, while `SelectMany` maps each item to a sequence and then flattens all those sequences into one.

- `customers.Select(c => c.Orders)` gives a sequence of order lists.
- `customers.SelectMany(c => c.Orders)` gives one flat sequence of orders.
- `SelectMany` is how you "unwrap" nested collections, much like a nested `foreach`.

```csharp
var classes = new[]
{
    new { Name = "A", Students = new[] { "Ravi", "Mia" } },
    new { Name = "B", Students = new[] { "Tom" } }
};

var nested = classes.Select(c => c.Students);    // 2 arrays
var flat = classes.SelectMany(c => c.Students);  // Ravi, Mia, Tom
```

## Q: How does GroupBy work in LINQ?
`GroupBy` splits a sequence into groups that share a key, returning a sequence of `IGrouping<TKey, TElement>`, where each group has a `Key` and can be enumerated for its items.

- You often follow it with `Select` to build a summary per group.
- Aggregates like `Count()`, `Sum()` and `Max()` work on each group.
- With Entity Framework, a `GroupBy` followed by aggregates is translated to SQL `GROUP BY`.

## Q: What is deferred execution in LINQ?
Deferred execution means a LINQ query is only a description of work; it does not run until you enumerate it, for example with `foreach`, `ToList()`, `Count()` or `First()`.

- The query sees the data as it is at enumeration time, not when it was written.
- Operators like `Where`, `Select` and `OrderBy` are deferred.
- Operators that return a single value or a collection, like `Sum`, `First` and `ToList`, run immediately.

```csharp
var numbers = new List<int> { 1, 2, 3 };
var big = numbers.Where(n => n > 1);  // nothing runs yet

numbers.Add(4);
Console.WriteLine(big.Count());       // 3, because 4 is included
```

## Q: Why does my LINQ query run twice when I loop over its result two times?
Because of deferred execution, each enumeration runs the whole query again, so a slow filter, a database query or a method with side effects executes once per loop.

```csharp
var active = users.Where(u => IsActive(u)); // query, not results

foreach (var u in active) Print(u);  // runs IsActive for all users
foreach (var u in active) Email(u);  // runs it all again
```

Fix it by materializing the results once with `ToList()` or `ToArray()`:

```csharp
var active = users.Where(u => IsActive(u)).ToList();
```

Tools and analyzers often flag this as "possible multiple enumeration". Materialize when you will reuse results, but keep queries deferred when you only enumerate once.

## Q: What is the difference between First and FirstOrDefault in LINQ?
`First` returns the first matching element and throws `InvalidOperationException` if there is none, while `FirstOrDefault` returns the type's default value, such as `null` or `0`, instead.

- Use `First` when an empty result means a bug and you want to fail fast.
- Use `FirstOrDefault` when "not found" is normal, and then check the result.
- For value types, a default of `0` can be confused with a real value; an overload lets you pass your own fallback.

```csharp
var nums = new List<int> { 5, 8, 12 };

int a = nums.First(n => n > 6);             // 8
int b = nums.FirstOrDefault(n => n > 50);   // 0
int c = nums.FirstOrDefault(n => n > 50, -1); // -1
// nums.First(n => n > 50);                 // throws
```

## Q: What is the difference between Single and First in LINQ?
`First` returns the first match and ignores any others, while `Single` requires exactly one match and throws if there are zero or more than one.

- Use `Single` when duplicates would mean bad data, such as looking up a unique email.
- `Single` must keep checking after it finds a match, so it can be slightly slower.
- `SingleOrDefault` returns default for zero matches but still throws for two or more.

## Q: When should I use Any() instead of Count() > 0 in LINQ?
Use `Any()` when you only need to know whether at least one item exists, because it stops at the first match, while `Count()` on a plain sequence walks through every item.

- With Entity Framework, `Any()` becomes an `EXISTS` query, which is cheaper than counting rows.
- On a `List<T>` or array, the `Count` or `Length` property is also instant, so `list.Count > 0` is fine there.
- `Any(predicate)` reads well: `orders.Any(o => o.IsLate)`.

## Q: Write a LINQ query that returns the names of the three highest-paid employees.
Sort with `OrderByDescending`, take three with `Take`, then project the names with `Select`.

```csharp
public record Employee(string Name, decimal Salary);

var staff = new List<Employee>
{
    new("Ana", 90_000), new("Ben", 120_000), new("Cy", 75_000), new("Dee", 110_000)
};

var top3 = staff
    .OrderByDescending(e => e.Salary)
    .Take(3)
    .Select(e => e.Name)
    .ToList();   // Ben, Dee, Ana
```

If two people can have the same salary, add `.ThenBy(e => e.Name)` after the sort so the order is stable and predictable.

## Q: How do you join two lists with LINQ?
Use `Join` with a key selector for each list and a result selector, which works like an SQL inner join and keeps only items with a matching key on both sides.

- For a left join, use `GroupJoin` plus `SelectMany` with `DefaultIfEmpty()`.
- When you only need lookups, a `Dictionary` or `ToLookup` can be simpler.

## Q: How do Distinct and DistinctBy differ in LINQ?
`Distinct` removes duplicates by comparing whole elements with their equality rules, while `DistinctBy` removes duplicates by a key you choose, keeping the first element for each key.

- For classes without custom equality, `Distinct` compares references, so two objects with the same data both stay.
- Records compare by value, so `Distinct` works on them as expected.
- `DistinctBy(p => p.Email)` is the easy way to keep one item per email.

## Q: When should I use a List<T> instead of an array in C#?
Use `List<T>` when the number of items changes, and an array when the size is fixed and known up front or you need the lowest overhead.

- An array has a fixed `Length`; you cannot add or remove items.
- `List<T>` grows automatically with `Add`, `Insert` and `Remove`, using an internal array that it resizes when full.
- Both give fast index access.
- If you know roughly how many items you will add, pass a capacity, like `new List<int>(1000)`, to avoid repeated resizing.

## Q: How do you safely read a value from a Dictionary in C#?
Use `TryGetValue`, which returns `true` and gives you the value when the key exists, instead of the indexer, which throws `KeyNotFoundException` for a missing key.

- `TryGetValue` does one lookup, while `ContainsKey` followed by the indexer does two.
- `GetValueOrDefault(key, fallback)` is a short option when a default is fine.

```csharp
var prices = new Dictionary<string, decimal> { ["pen"] = 10m };

if (prices.TryGetValue("book", out var price))
    Console.WriteLine(price);
else
    Console.WriteLine("Not found");

decimal p = prices.GetValueOrDefault("book", 0m);
```

## Q: What is a HashSet<T> and when should I use it?
A `HashSet<T>` is a collection of unique items with very fast lookups, so use it when you need to check "have I seen this?" or remove duplicates.

- `Contains`, `Add` and `Remove` are close to constant time, unlike `List<T>.Contains`, which scans every item.
- `Add` returns `false` if the item is already there.
- It has no order and no index access.
- It supports set operations such as `UnionWith`, `IntersectWith` and `ExceptWith`.

## Q: Why does removing items from a List inside a foreach loop throw an exception?
`foreach` uses an enumerator that detects the list was changed and throws `InvalidOperationException` ("Collection was modified"), because continuing could skip or repeat items.

```csharp
foreach (var item in items)
    if (item.IsExpired) items.Remove(item); // throws
```

Fixes:

```csharp
items.RemoveAll(i => i.IsExpired);                 // best for List<T>

for (int i = items.Count - 1; i >= 0; i--)          // loop backwards
    if (items[i].IsExpired) items.RemoveAt(i);

foreach (var item in items.ToList())                // loop over a copy
    if (item.IsExpired) items.Remove(item);
```

`RemoveAll` is the simplest and does the work in a single pass.

## Q: What is Span<T> in C# and why is it fast?
`Span<T>` is a lightweight view over a contiguous block of memory, such as an array, part of an array or stack memory, that lets you read and slice data without copying or allocating.

- Slicing with `span.Slice(2, 3)` or `span[2..5]` creates a new view, not a new array.
- It is a `ref struct`, so it lives only on the stack: it cannot be a field of a class or be held across an `await`.
- `ReadOnlySpan<char>` is great for parsing strings without creating substrings.
- Use `Memory<T>` when you need to store the view or use it in async code.

## Q: Which collection type should a public method parameter accept in C#?
Accept the most general interface that gives you what you need, often `IEnumerable<T>` for read-only looping or `IReadOnlyList<T>` when you need a count and index access.

- `IEnumerable<T>` accepts lists, arrays, sets and LINQ queries.
- `IReadOnlyCollection<T>` adds `Count`; `IReadOnlyList<T>` adds an indexer.
- Accept `IList<T>` or `ICollection<T>` only if the method really must add or remove items.
- For return types, it is common to be more specific, such as returning `List<T>` or `IReadOnlyList<T>`.

## Q: What is ConcurrentDictionary used for in C#?
`ConcurrentDictionary<TKey, TValue>` is a thread-safe dictionary that many threads can read and write at the same time without you adding your own locks.

- Use atomic helpers like `GetOrAdd`, `AddOrUpdate` and `TryRemove` instead of "check then add", which is racy.
- The factory passed to `GetOrAdd` can run more than once under contention, so keep it cheap and free of side effects, or store a `Lazy<T>`.
- For single-threaded code, a normal `Dictionary` is faster.

## Q: What does it mean that strings are immutable in C#?
Immutable means a `string` object can never change after it is created; methods like `Replace`, `ToUpper` or `+` return a new string and leave the original as it was.

- This makes strings safe to share between threads and to use as dictionary keys.
- A common bug is calling `name.Trim();` and ignoring the result; you must write `name = name.Trim();`.
- Building a string in a loop with `+` creates many temporary strings, which is why `StringBuilder` exists.

```csharp
string s = "hello";
s.ToUpper();          // result thrown away
Console.WriteLine(s); // hello
s = s.ToUpper();
Console.WriteLine(s); // HELLO
```

## Q: When should I use StringBuilder instead of string concatenation?
Use `StringBuilder` when you build a string in many steps, especially inside a loop, because it appends into one growable buffer instead of creating a new string each time.

- For a few pieces, `+` or string interpolation is simpler and just as fast.
- In a loop with hundreds or thousands of appends, `StringBuilder` avoids lots of allocations and copying.
- `string.Join` is often the cleanest choice for joining a list with a separator.

```csharp
var sb = new StringBuilder();
for (int i = 1; i <= 5; i++)
    sb.Append("Line ").Append(i).AppendLine();

string report = sb.ToString();
string csv = string.Join(",", new[] { "a", "b", "c" });
```

## Q: What is string interpolation in C#?
String interpolation builds a string by placing expressions inside braces in a string that starts with `$`, such as `$"Hello {name}"`, which is easier to read than concatenation.

- You can add format specifiers after a colon: `{price:C}`, `{date:yyyy-MM-dd}`, `{ratio:P1}`.
- Alignment goes after a comma: `{name,-10}` left-aligns in 10 characters.
- To show a literal brace, double it: `{{` and `}}`.
- Formatting uses the current culture, so use `string.Create(CultureInfo.InvariantCulture, ...)` or `FormattableString.Invariant` for culture-neutral output.

## Q: How do you compare two strings ignoring case correctly in C#?
Use `string.Equals(a, b, StringComparison.OrdinalIgnoreCase)` for identifiers, keys and file names, instead of calling `ToLower()` or `ToUpper()` on both strings.

- `ToLower()` creates new strings and can give wrong results in some cultures.
- `Ordinal` compares the raw characters and is fast and predictable.
- Use `CurrentCultureIgnoreCase` only for text shown to users, such as sorting names in a UI.
- Collections accept comparers too, like `new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase)`.

```csharp
bool same = string.Equals("Admin", "ADMIN", StringComparison.OrdinalIgnoreCase); // true
bool starts = "Report.PDF".EndsWith(".pdf", StringComparison.OrdinalIgnoreCase); // true
```

## Q: What is a raw string literal in C#?
A raw string literal starts and ends with at least three double quotes (`"""`) and keeps its content exactly as written, so quotes and backslashes need no escaping.

- It is ideal for JSON, SQL, regular expressions and HTML inside code.
- In a multi-line raw string, the indentation of the closing quotes is removed from every line.
- Combine with `$` for interpolation; with `$$`, braces need doubling to become holes, so single braces stay literal.

```csharp
string json = """
    { "name": "Ana", "city": "Pune" }
    """;
string pattern = """\d{3}-\d{4}""";   // no escaping needed

int id = 7;
string body = $$"""{ "id": {{id}} }""";
```

## Q: How do you check whether a string is null, empty or only spaces?
Use `string.IsNullOrWhiteSpace(s)`, which returns `true` for `null`, an empty string `""` and strings that contain only spaces, tabs or new lines.

- `string.IsNullOrEmpty(s)` treats `"   "` as a real value, which is usually not what you want for user input.
- `string.Empty` and `""` are the same value; use whichever your team prefers.
- Checking `s.Length == 0` throws if `s` is `null`.

## Q: What is the difference between throw and throw ex in a catch block?
`throw;` rethrows the current exception and keeps its original stack trace, while `throw ex;` restarts the stack trace at that line, hiding where the error really happened.

- Always use plain `throw;` when you log and rethrow.
- If you want to add context, wrap it: `throw new OrderException("Save failed", ex);` keeps the original as `InnerException`.

```csharp
try
{
    SaveOrder(order);
}
catch (SqlException ex)
{
    logger.LogError(ex, "Saving order {Id} failed", order.Id);
    throw;        // good: original stack trace kept
    // throw ex;  // bad: stack trace now points here
}
```

## Q: What is an exception filter in C#?
An exception filter is a `when` condition on a `catch` clause, so the block runs only if the condition is true; otherwise the exception keeps travelling up as if that catch did not exist.

- It avoids catching and rethrowing just to check a property.
- The stack is not unwound when the filter is false, so debuggers and crash dumps still show the original throw location.

```csharp
try
{
    await client.GetStringAsync(url);
}
catch (HttpRequestException ex) when (ex.StatusCode == HttpStatusCode.NotFound)
{
    Console.WriteLine("Page not found");
}
```

Other status codes are not caught here and continue to the caller.

## Q: Why is wrapping everything in catch (Exception) considered bad practice?
Catching every `Exception` hides real bugs, such as null references or invalid states, and often lets the program continue in a broken state with no clear error.

- Catch only the specific exceptions you can actually handle, like `IOException` when a file is locked.
- An empty catch block, which "swallows" the error, is the worst case because nobody ever learns about the failure.
- A single top-level handler that logs unexpected errors is fine, for example exception-handling middleware in ASP.NET Core.
- If you catch broadly to log, rethrow with `throw;`.

## Q: How do you create a custom exception class in C#?
Derive from `Exception`, give it a name ending in `Exception`, and add the standard constructors, including one that accepts an inner exception.

- Add properties for extra data that callers may need, such as an order id.
- Create a custom exception only when callers need to catch that case separately; otherwise use built-in ones like `ArgumentException` or `InvalidOperationException`.

```csharp
public class InsufficientFundsException : Exception
{
    public decimal Needed { get; }

    public InsufficientFundsException() { }
    public InsufficientFundsException(string message) : base(message) { }
    public InsufficientFundsException(string message, Exception inner)
        : base(message, inner) { }
    public InsufficientFundsException(decimal needed)
        : base($"Need {needed} more.") => Needed = needed;
}
```

## Q: How do you implement IDisposable correctly in a simple class?
For a sealed class that only holds other disposable objects, implement `Dispose()` to dispose them, make it safe to call more than once, and skip the finalizer.

- The full "dispose pattern" with `Dispose(bool)` and a finalizer is only needed when you directly own unmanaged resources, which is rare; prefer `SafeHandle` for those.
- After disposal, methods can throw `ObjectDisposedException`.

```csharp
public sealed class ReportWriter(string path) : IDisposable
{
    private readonly StreamWriter _writer = new(path);
    private bool _disposed;
    public void Write(string line)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _writer.WriteLine(line);
    }

    public void Dispose() { if (_disposed) return; _writer.Dispose(); _disposed = true; }
}
```

## Q: What is IAsyncDisposable and when do you use await using?
`IAsyncDisposable` lets an object clean up asynchronously through `DisposeAsync()`, and `await using` calls it for you, which matters when cleanup involves I/O such as flushing a stream.

- Types like `FileStream`, `DbConnection`, `DbContext` and `Utf8JsonWriter` implement it.
- Use `await using` inside async methods when the type supports it, so cleanup does not block a thread.
- A class can implement both `IDisposable` and `IAsyncDisposable`.

## Q: What is the difference between Dispose and a finalizer in C#?
`Dispose` is called by your code at a known time to release resources immediately, while a finalizer is called by the garbage collector at some unknown later time, if ever.

- A finalizer, written `~MyClass()`, is a safety net for unmanaged resources that someone forgot to release.
- Objects with finalizers live longer and cost more for the garbage collector.
- When `Dispose` runs, call `GC.SuppressFinalize(this)` so the finalizer is skipped.
- Most classes never need a finalizer; they only wrap other `IDisposable` objects, so plain `Dispose` is enough.

## Q: Why is async void dangerous in C#?
An `async void` method cannot be awaited, so callers cannot know when it finishes, and an exception thrown inside it cannot be caught by the caller and can crash the process.

- Return `Task` (or `Task<T>`) from async methods instead.
- The only normal use of `async void` is event handlers, such as a button click handler, whose signature must return `void`.
- In event handlers, wrap the body in `try`/`catch` so errors are handled.

```csharp
// Bad: errors escape and nobody can await it
async void SaveBad() => await File.WriteAllTextAsync("a.txt", "x");

// Good
async Task SaveGood() => await File.WriteAllTextAsync("a.txt", "x");
```

## Q: Why can calling .Result or .Wait() on a Task cause a deadlock?
In apps with a synchronization context, such as WinForms, WPF or classic ASP.NET, `.Result` blocks the only thread that the awaited code needs to resume on, so each side waits forever.

- The async method tries to continue on the UI thread, but that thread is stuck waiting in `.Result`.
- ASP.NET Core has no synchronization context, so it usually does not deadlock, but blocking still wastes thread-pool threads and hurts throughput.
- The fix is "async all the way": make the caller `async` and `await` the task.

```csharp
// Bad (can deadlock in a UI app)
var data = LoadAsync().Result;

// Good
var data = await LoadAsync();
```

## Q: What does ConfigureAwait(false) do in C#?
`ConfigureAwait(false)` tells an `await` not to resume on the captured synchronization context, so the rest of the method can continue on any thread-pool thread.

- It is mainly useful in general-purpose library code, where it avoids deadlocks and a small overhead when the library is used from UI apps.
- Do not use it in UI code that touches controls after the `await`, because you may no longer be on the UI thread.
- In ASP.NET Core app code there is no synchronization context, so it makes little difference there.

## Q: How do you cancel an async operation with a CancellationToken?
Create a `CancellationTokenSource`, pass its `Token` down through every async call that accepts one, and call `Cancel()` or set a timeout when the work should stop.

- Built-in async methods throw `OperationCanceledException` when the token is cancelled.
- In your own loops, call `token.ThrowIfCancellationRequested()`.
- In ASP.NET Core, an action can take a `CancellationToken` parameter that fires when the client disconnects.

```csharp
using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(5));
try
{
    string html = await http.GetStringAsync(url, cts.Token);
}
catch (OperationCanceledException)
{
    Console.WriteLine("Timed out or cancelled");
}
```

## Q: What is ValueTask and when should I use it instead of Task?
`ValueTask<T>` is a struct-based alternative to `Task<T>` that avoids a heap allocation when a method often completes synchronously, for example when it returns a cached value.

- Use it in hot paths where measurements show allocations matter; `Task` remains the safe default.
- A `ValueTask` should be awaited only once; do not await it twice or read `.Result` before it completes.
- If you need to store it or await it several times, call `.AsTask()`.

```csharp
private readonly Dictionary<int, string> _cache = new();

public ValueTask<string> GetNameAsync(int id)
{
    if (_cache.TryGetValue(id, out var name))
        return ValueTask.FromResult(name);       // no allocation
    return new ValueTask<string>(LoadAndCacheAsync(id));
}
```

## Q: How do you run several async tasks at the same time and wait for all of them?
Start all the tasks first, without awaiting each one, and then `await Task.WhenAll(...)`, so the operations overlap instead of running one after another.

- Awaiting each call in sequence makes the total time the sum of all calls; `WhenAll` makes it roughly the slowest call.
- `await Task.WhenAll` throws the first exception; the task's `Exception` property holds all of them.
- With `Task<T>`, `WhenAll` returns an array of results in the same order.

```csharp
Task<string> usersTask = http.GetStringAsync(usersUrl);
Task<string> ordersTask = http.GetStringAsync(ordersUrl);

string[] results = await Task.WhenAll(usersTask, ordersTask);
Console.WriteLine(results[0].Length + results[1].Length);
```

Be careful with Entity Framework: one `DbContext` must not run two queries at the same time.

## Q: Why should I use Task.Delay instead of Thread.Sleep in async code?
`Thread.Sleep` blocks the current thread for the whole wait, while `await Task.Delay` frees the thread and resumes the method later, so other work can use that thread meanwhile.

- In a web server, blocked threads reduce how many requests you can handle.
- In a UI app, `Thread.Sleep` on the UI thread freezes the window.
- `Task.Delay` also accepts a `CancellationToken`, so the wait can be cancelled.

## Q: What is boxing and unboxing in C#?
Boxing wraps a value type, such as an `int`, in an object on the heap so it can be treated as `object` or an interface; unboxing copies the value back out.

- Each box is a heap allocation, so boxing inside hot loops adds garbage-collection pressure.
- Unboxing must use the exact type: a boxed `int` cannot be unboxed directly to `long`.
- Generics such as `List<int>` avoid boxing, unlike the old non-generic `ArrayList`.

```csharp
int n = 42;
object boxed = n;          // boxing
int back = (int)boxed;     // unboxing

// long bad = (long)boxed; // InvalidCastException
long ok = (int)boxed;      // unbox, then convert
```

## Q: What is the difference between == and Equals in C#?
For most classes, `==` checks whether two references point to the same object, while `Equals` is a virtual method that types override to compare values; some types, like `string`, change both.

- `string` overloads `==` to compare characters, so `"ab" == "ab"` is `true`.
- Records generate value-based `Equals` and `==`.
- For value types, `==` must be defined by the type; `Equals` compares field values by default.
- `==` is chosen at compile time, so with variables typed as `object` it compares references even for strings.

## Q: Why must you override GetHashCode when you override Equals?
Hash-based collections like `Dictionary` and `HashSet` first compare hash codes, so two objects that are equal must return the same hash code, or lookups will fail to find them.

- Base `GetHashCode` on the same fields used in `Equals`.
- `HashCode.Combine(...)` produces a good hash from several fields.
- Avoid changing those fields while the object is in a hash collection.
- Records generate both methods for you.

## Q: What is a static class in C# and when should you use one?
A static class cannot be instantiated or inherited and can contain only static members, so it is a holder for helpers that need no object state, like `Math` or extension methods.

- Use it for pure utility functions and extension method containers.
- Avoid static classes that keep changing global state; that makes testing hard and causes thread-safety problems.
- For services that need configuration or test doubles, prefer a normal class registered with dependency injection.

## Q: What is a partial class in C#?
A partial class splits one class definition across several files with the `partial` keyword; the compiler merges all parts into a single class.

- It is widely used for generated code: tools and source generators write one part, and you write the other without your code being overwritten.
- All parts must use `partial` and live in the same assembly and namespace.
- Partial methods let generated code declare a method that your part implements.
- Splitting a huge class into partial files to hide its size is usually a design smell.

## Q: What are tuples in C# and how do you deconstruct them?
Tuples group several values into one lightweight value, such as `(string Name, int Age)`, and deconstruction unpacks them into separate variables in one statement.

- Modern C# tuples are `ValueTuple` structs with optional element names.
- They are handy for returning two or three values from a private method without creating a class.
- Tuples support `==` element by element.
- For public APIs or data that travels far, a record usually communicates meaning better.

```csharp
(int Min, int Max) Range(int[] values) => (values.Min(), values.Max());

var (min, max) = Range([4, 9, 1]);
Console.WriteLine($"{min}..{max}");   // 1..9

int x = 1, y = 2;
(x, y) = (y, x);                      // swap two variables
```

## Q: What are attributes in C#?
Attributes are metadata you attach to code elements in square brackets, such as `[Obsolete]` or `[Required]`, that compilers, frameworks or your own code read later.

- The compiler uses some directly, like `[Obsolete]` producing a warning.
- Frameworks read others through reflection, such as validation attributes in ASP.NET Core.
- You create your own by deriving from `Attribute`; `AttributeUsage` controls where it can be applied.

## Q: What is reflection in C# and what are its downsides?
Reflection lets code inspect types, properties, methods and attributes at runtime, and even create objects or call methods by name, using `System.Reflection` and `Type`.

- Serializers, ORMs, test runners and dependency injection containers rely on it.
- It is slower than normal calls, and errors such as misspelled member names appear only at runtime.
- It can break with trimming or Native AOT, because the compiler may remove members it thinks are unused.
- Source generators are often a faster, compile-time alternative.

## Q: How do you make a class immutable in C#?
Make every piece of state read-only after construction: use get-only or `init` properties, `readonly` fields, and never expose mutable collections directly.

- Set all values in the constructor or object initializer, and validate them there.
- Expose collections as `IReadOnlyList<T>` backed by a copy, or use `ImmutableArray<T>` or `ImmutableList<T>`.
- Return a new object for "changes", like `with` on records.
- Immutable objects are thread-safe to share and easy to reason about.

## Q: What are primary constructors on regular classes in C# 12?
A primary constructor puts parameters right after the class name, such as `class OrderService(ILogger log)`, and those parameters are available throughout the class body.

- Unlike records, a class does not get public properties from them; they are just parameters.
- Captured parameters are mutable and not `readonly`, so assign them to a `readonly` field if you want protection.
- Other constructors must call the primary one with `: this(...)`.
- They remove a lot of dependency injection boilerplate.

```csharp
public class OrderService(ILogger<OrderService> logger, IOrderRepository repo)
{
    public async Task PlaceAsync(Order order)
    {
        logger.LogInformation("Placing order {Id}", order.Id);
        await repo.AddAsync(order);
    }
}
```

## Q: What are collection expressions in C# 12?
Collection expressions use square brackets, such as `[1, 2, 3]`, to create arrays, lists, spans and other collection types with one consistent syntax decided by the target type.

- `[]` creates an empty collection.
- The spread element `..` inlines another collection: `[..first, ..second, 99]`.
- They work for arrays, `List<T>`, `Span<T>`, `ImmutableArray<T>` and types that opt in.
- The target type must be known, so `var x = [1, 2];` does not compile.

```csharp
int[] a = [1, 2, 3];
List<string> names = ["Ana", "Ben"];
Span<int> span = [4, 5];
int[] all = [..a, ..span, 6];   // 1, 2, 3, 4, 5, 6
List<int> empty = [];
```
