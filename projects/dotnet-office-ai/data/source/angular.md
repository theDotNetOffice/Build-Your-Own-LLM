# Topic: Angular

## Q: How do I create a new Angular project with the Angular CLI?

Install the CLI globally with `npm install -g @angular/cli`, then run `ng new shop-app` and start the app with `ng serve` inside the new folder.

- The CLI asks which stylesheet format you want and whether to enable server-side rendering (SSR).
- New projects use standalone components, so there is no `AppModule`; app-wide setup such as routing and HTTP lives in `app.config.ts`.
- `ng serve` starts a development server, usually on port 4200, and reloads the browser every time you save a file.
- Add `--open` to `ng serve` to launch the browser automatically.

## Q: What does ng generate component do?

`ng generate component` (short form `ng g c`) creates a component with its TypeScript class, HTML template, stylesheet and a test (spec) file.

- The path decides the folder, so `ng g c products/product-list` lands inside `src/app/products`.
- Options such as `--skip-tests` and `--inline-style` change what gets generated.
- Generated components are standalone; to use one, add it to another component's `imports` array.
- In Angular 17 and 18 the decorator includes `standalone: true`; from Angular 19 standalone is the default and the flag is left out.
- The same command family creates services (`ng g s`), pipes, directives, guards and interceptors.

## Q: What is the difference between ng serve and ng build?

`ng serve` compiles the app in memory and runs a local development server with live reload, while `ng build` writes optimized files to the `dist` folder for deployment.

- `ng serve` uses the development configuration by default: source maps, no minification and fast rebuilds.
- `ng build` uses the production configuration by default: minification, tree shaking (removing unused code) and hashed file names for browser caching.
- `ng build --configuration development` gives an unminified build when you need to debug a deployment.
- Never deploy what `ng serve` produces; deploy the output of `ng build`.

## Q: What are the four kinds of data binding in Angular?

Angular has interpolation, property binding, event binding and two-way binding, which differ in the direction data flows between the component class and the template.

- Interpolation `{{ value }}`: class to template, rendered as text.
- Property binding `[src]="imageUrl"`: class to a DOM or component property.
- Event binding `(click)="save()"`: template to class, when something happens.
- Two-way binding `[(ngModel)]="search"`: both directions, a property binding and an event binding combined.

Two-way binding is mostly used with form inputs and components that declare a `model()` input.

## Q: What is the difference between interpolation and property binding?
Interpolation converts an expression to a string and inserts it as text, while property binding sets a DOM or component property to the real value, keeping its type.

- Use interpolation for text content: `<p>Hello {{ name() }}</p>`.
- Use property binding for booleans, numbers and objects: `[disabled]="isSaving()"`.
- A classic mistake is `<button disabled="{{ false }}">`. The button stays disabled, because interpolation turns the value into the string "false", and any non-empty string is truthy. `[disabled]="false"` works correctly.

## Q: How do I handle a click event and read input values in an Angular template?
Wrap the event name in parentheses and call a component method; a template reference variable such as `#box` gives you direct access to the element.

```html
<button (click)="addToCart(product)">Add</button>
<input #box (keyup.enter)="search(box.value)" />
```

```typescript
addToCart(p: Product) { this.cart.add(p); }
search(term: string) { this.term.set(term); }
```

- `keyup.enter` is a key filter, so the handler runs only when Enter is pressed.
- The special variable `$event` holds the DOM event, or the emitted value for a custom component event.
- Keep handlers short and move real logic into the class or a service.

## Q: How does two-way binding with ngModel work in a standalone component?

`[(ngModel)]` keeps an input and a component value in sync, but you must first add `FormsModule` to the standalone component's `imports` array.

- With `<input [(ngModel)]="query" />`, typing updates `query`, and setting `query` in code updates the field.
- The "banana in a box" syntax `[( )]` is shorthand for `[ngModel]="query"` plus `(ngModelChange)="query = $event"`.
- Without `FormsModule` you get an error saying `ngModel` is not a known property of `input`.
- Two-way binding also accepts a writable signal, for example `query = signal('')`.

## Q: How do I add CSS classes or styles conditionally in a template?
Use class and style bindings: `[class.name]` toggles one class, `[class]` accepts an object, and `[style.property]` sets a single style value.

```html
<li [class.active]="item.id === selectedId()">{{ item.name }}</li>
<div [class]="{ error: hasError(), compact: isCompact }"></div>
<div [style.width.px]="barWidth()"></div>
<p [style.color]="isLate() ? 'red' : 'inherit'">Due date</p>
```

- The `.px` suffix appends the unit for you.
- These built-in bindings need no import, so they are preferred over `NgClass` and `NgStyle` in new code.
- Keep the conditions simple; move complex logic into a `computed()` signal.

## Q: How do I pass data from a parent component to a child using input()?
Declare a field with the `input()` function in the child, then bind to it with property binding in the parent; the child reads the value as a signal.

```typescript
// child component
export class ProductCard {
  product = input.required<Product>();
  showPrice = input(true);
}
```

```html
<!-- parent template -->
<app-product-card [product]="selected()" [showPrice]="false" />
```

- `input()` returns a read-only signal, so you read it with `this.product()` and cannot overwrite it inside the child.
- Because it is a signal, you can derive values with `computed()` instead of reacting in `ngOnChanges`.

## Q: What is the difference between the input() function and the @Input decorator?

Both declare component inputs, but `input()` returns a read-only signal, while `@Input()` is a plain property that Angular assigns whenever the bound value changes.

- Compare `@Input() title = ''` with `title = input('')`; the second is read as `this.title()`.
- With `input()` you can use `computed()` and `effect()` directly, with no need for `ngOnChanges`.
- An `@Input()` value can be overwritten inside the child, which can hide bugs; signal inputs cannot.
- Both support required inputs: `input.required<T>()` versus `@Input({ required: true })`. `@Input` is still fully supported, so existing code needs no urgent rewrite.

## Q: How do I make an input required or convert a string attribute to a boolean?

Use `input.required<T>()` for a required input, and the `transform` option with `booleanAttribute` or `numberAttribute` to convert attribute values.

- `total = input.required<number>()` makes a missing binding a template compile error.
- `disabled = input(false, { transform: booleanAttribute })` lets the parent write a bare `disabled` attribute, which arrives as an empty string and becomes `true`.
- `pageSize = input(10, { transform: numberAttribute })` turns `pageSize="25"` into the number 25.
- Import both helpers from `@angular/core`.

## Q: How do I send an event from a child component to its parent with output()?
Declare an output with the `output()` function, call `emit()` with a value, and listen in the parent with event binding.

```typescript
export class DeleteButton {
  itemId = input.required<number>();
  deleted = output<number>();

  onClick() {
    this.deleted.emit(this.itemId());
  }
}
```

```html
<app-delete-button [itemId]="order.id" (deleted)="removeOrder($event)" />
```

- In the parent, `$event` is the emitted value, here a number.
- `output()` replaces the older `@Output() deleted = new EventEmitter<number>()` style and looks the same from the parent.
- Outputs do not bubble through the DOM; only the direct parent can listen.

## Q: What does model() do in an Angular component?
`model()` creates a writable signal input that supports two-way binding, so when the child changes the value, the parent's bound value updates too.

```typescript
export class Rating {
  value = model(0);

  rate(stars: number) {
    this.value.set(stars);
  }
}
```

```html
<app-rating [(value)]="productRating" />
```

- Behind the scenes Angular creates an input named `value` and an output named `valueChange`.
- The parent can bind either a plain property or a writable signal.
- Use `input()` when the child only reads data, and `model()` when the child owns edits, such as toggles, pickers or custom form controls.

## Q: How do I create and update a writable signal?

Call `signal(initialValue)` to create it, read it by calling it like a function, and change it with `set()` or `update()`.

- `count = signal(0)` creates a signal holding 0, and `this.count()` reads it.
- `set()` replaces the value: `this.user.set(null)`.
- `update()` calculates the new value from the old one: `this.count.update(c => c + 1)`.
- In a template, read it with parentheses, as in `{{ count() }}`. Use `asReadonly()` when a service exposes a signal, so other code cannot change it directly.

## Q: What is computed() and when should I use it?
`computed()` creates a read-only signal whose value is derived from other signals and recalculated only when one of those signals changes.

```typescript
items = signal<CartItem[]>([]);
total = computed(() =>
  this.items().reduce((sum, i) => sum + i.price * i.qty, 0)
);
isEmpty = computed(() => this.items().length === 0);
```

- Computed values are lazy and memoized (cached): the function runs only when the value is read after a dependency changed.
- Dependencies are tracked automatically from the signals read inside the function.
- Use it for any value you can calculate from existing state, such as totals, filtered lists or flags, instead of storing a second copy that can get out of sync.

## Q: What is effect() and when should I avoid using it?
`effect()` runs a function whenever the signals it reads change, which suits side effects such as logging, saving to localStorage or updating a non-Angular library.

```typescript
constructor() {
  effect(() => {
    localStorage.setItem('theme', this.theme());
  });
}
```

- Create it in an injection context, such as the constructor or a field initializer; it is cleaned up automatically when the component is destroyed.
- It always runs at least once, and runs are scheduled rather than immediate.
- Avoid using effects to copy one signal into another. Use `computed()` or `linkedSignal()` instead, which keeps data flow predictable and avoids extra change detection.

## Q: Why does my computed signal not update after I push an item into an array signal?
Signals compare values by reference, so pushing into the same array and returning it from `update()` keeps the reference unchanged, and Angular sees no change.

```typescript
// Wrong: same array reference, no notification
this.items.update(list => { list.push(item); return list; });

// Right: return a new array
this.items.update(list => [...list, item]);
```

- The default equality check is `Object.is`, which returns true for the same object.
- Treat signal values as immutable: create new arrays and objects with spread syntax.
- The same rule applies to objects: `this.user.update(u => ({ ...u, name }))`.

## Q: What is linkedSignal() used for?
`linkedSignal()` creates a writable signal that resets itself from a computation whenever its source signals change, while still letting you set it manually in between.

```typescript
options = signal(['Standard', 'Express']);
selected = linkedSignal(() => this.options()[0]);

choose(option: string) {
  this.selected.set(option); // user choice
}
// When options change, selected resets to the first option
```

- It fits "default selection" cases, such as a selected item that should reset when the list is reloaded.
- `computed()` cannot be set, and an `effect()` that writes another signal is harder to follow, so `linkedSignal()` is the cleaner tool here.
- An object form with `source` and `computation` also gives you the previous value when deciding the new one.

## Q: How do I use @if with else-if and else blocks in a template?
Write `@if (condition) { ... }` and chain `@else if` and `@else` blocks; you can also store the condition's value in a variable with `as`.

```html
@if (user(); as u) {
  <p>Welcome, {{ u.name }}</p>
} @else if (loading()) {
  <app-spinner />
} @else {
  <a routerLink="/login">Sign in</a>
}
```

- The built-in control flow needs no import, unlike `*ngIf`, which comes from `CommonModule`.
- `as u` gives a non-null variable inside the block, which is handy with signals and async values.
- Content in a false branch is not created at all; it is not just hidden with CSS.

## Q: Why does @for require a track expression?

`track` tells Angular how to identify each item, so when the list changes it can reuse existing DOM elements instead of destroying and recreating all of them.

- Track by a stable, unique key such as a database id: `@for (order of orders(); track order.id)`.
- `track $index` is acceptable only for static lists that never reorder.
- Tracking by the object itself (`track order`) breaks reuse when data is reloaded from an API, because every response creates new objects.
- A missing `track` is a compile error, which prevents the classic mistake of forgetting `trackBy` with `*ngFor`.

## Q: What extra variables and blocks can I use inside an @for loop?

`@for` provides implicit variables such as `$index`, `$first`, `$last`, `$even`, `$odd` and `$count`, plus an `@empty` block shown when the collection has no items.

- Create aliases with `let`, for example `track task.id; let i = $index, last = $last`; aliases help in nested loops where names would clash.
- `$count` is the total number of items, and `$even` or `$odd` are handy for striped table rows.
- Put an `@empty { ... }` block straight after the loop's closing brace to show a message such as "No tasks yet"; it replaces a separate `@if` length check.

## Q: How do I use @switch in an Angular template?

Write `@switch (expression)` with `@case (value)` blocks and an optional `@default`; Angular renders the first case that matches using strict equality (===).

- Example: `@switch (order.status)` with `@case ('shipped')`, `@case ('pending')` and a `@default` block for anything else.
- There is no fall-through between cases, so no `break` is needed.
- Like `@if`, it needs no import and replaces the older `ngSwitch` directives.
- Use it when one value chooses between several views, instead of a long `@if` and `@else if` chain.

## Q: What is a @defer block and when should I use it?
A `@defer` block lazily loads the standalone components, directives and pipes inside it, so their code goes into a separate chunk that downloads only when a trigger fires.

```html
@defer (on viewport) {
  <app-reviews [productId]="id()" />
} @placeholder {
  <p>Reviews</p>
} @loading (minimum 300ms) {
  <app-spinner />
}
```

- Use it for heavy, below-the-fold or rarely used parts such as charts, comment sections and rich editors.
- It shrinks the initial bundle and speeds up the first page load.
- A dependency is deferred only if nothing outside the block, in eagerly loaded code, also references it.

## Q: Which triggers and extra blocks does @defer support?

By default `@defer` loads when the browser is idle, and you can change that with triggers such as `on viewport`, `on interaction`, `on hover`, `on timer(2s)`, `on immediate` or a `when` condition.

- `@placeholder` shows before loading starts; with `on viewport` it is the element Angular watches.
- `@loading` shows while the chunk downloads; its `minimum` and `after` options prevent flicker.
- `@error` shows if loading fails.
- `prefetch on idle` downloads the code early but renders only when the main trigger fires, as in `@defer (on interaction; prefetch on idle)`.

## Q: Should I still use *ngIf and *ngFor in new Angular code?

No, new code should use the built-in `@if`, `@for` and `@switch` blocks, which need no imports, type-check better and make list tracking mandatory.

- The old structural directives still work, so existing templates do not break.
- The CLI includes an automatic migration: run `ng generate @angular/core:control-flow` in the project.
- Review the result afterwards: simple cases convert cleanly, but complex `else` templates or `trackBy` functions may need manual cleanup.
- Mixing both styles in one project is fine during a gradual migration.

## Q: How do I use built-in pipes like date, currency and uppercase?

Apply a pipe in a template with the `|` operator, pass options after colons, and chain pipes from left to right; in a standalone component, import each pipe class you use.

- `{{ order.createdAt | date: 'dd MMM yyyy' }}` formats a date, and `{{ order.total | currency: 'USD' }}` formats money.
- Chaining looks like `{{ name | slice: 0 : 20 | uppercase }}`.
- Add `DatePipe`, `CurrencyPipe` or `UpperCasePipe` to the component's `imports` array.
- Pipes only change how a value is displayed; the data stays the same. Other built-ins include `number` (DecimalPipe), `percent`, `json`, `titlecase`, `keyvalue` and `async`.

## Q: How do I create a custom pipe in Angular?
Create a class decorated with `@Pipe`, implement `PipeTransform`, put the logic in `transform()`, then import the pipe into any component that uses it.

```typescript
import { Pipe, PipeTransform } from '@angular/core';

@Pipe({ name: 'truncate' })
export class TruncatePipe implements PipeTransform {
  transform(value: string | null, limit = 30): string {
    if (!value) return '';
    return value.length > limit ? value.slice(0, limit) + '...' : value;
  }
}
```

```html
<p>{{ product.description | truncate: 50 }}</p>
```

- `ng g pipe truncate` generates the file and a test.
- Extra arguments after the colon map to extra `transform` parameters.

## Q: What is the difference between pure and impure pipes?
A pure pipe runs only when its input value or arguments change by reference, while an impure pipe (`pure: false`) runs on every change detection cycle.

- Pipes are pure by default, which makes them cheap.
- An impure pipe can notice changes inside an array or object, but it may run many times per second and slow the page.
- The built-in `async` pipe is impure because it must check for new values from an Observable or Promise.
- Prefer immutable data or a `computed()` signal over writing your own impure pipes.

## Q: What does the async pipe do?
The `async` pipe subscribes to an Observable or Promise from the template, returns its latest value, and unsubscribes automatically when the component is destroyed.

```typescript
products$ = inject(ProductService).getAll();
```

```html
@if (products$ | async; as products) {
  @for (p of products; track p.id) { <li>{{ p.name }}</li> }
} @else {
  <p>Loading...</p>
}
```

- Import `AsyncPipe` into the standalone component.
- It prevents memory leaks from forgotten manual subscriptions and marks OnPush components for checking when a new value arrives.
- Every `| async` creates its own subscription, so do not repeat it on the same HTTP Observable; alias it once with `as` or convert it with `toSignal()`.

## Q: Why does my pure pipe not update when I add an item to the array it filters?

A pure pipe reruns only when its input reference changes, and `push()` mutates the same array, so Angular skips the pipe and shows stale output.

- Fix it by replacing the array instead of mutating it: `this.products = [...this.products, newProduct]`.
- With a signal, `this.products.update(list => [...list, newProduct])` does the same.
- Making the pipe impure also "works", but it then runs on every change detection cycle, so treat it as the last resort.
- The same reference rule explains many "view not updating" bugs with OnPush components and signals.

## Q: What is the difference between components, attribute directives and structural directives?
A component is a directive with its own template, an attribute directive changes the look or behaviour of an existing element, and a structural directive adds or removes elements from the DOM.

- Component example: `<app-product-card>` renders its own HTML.
- Attribute directive example: a custom `appHighlight` that colours an element on hover; built-in ones include `NgClass` and `NgModel`.
- Structural directive example: `*ngIf` or a custom `*appUnless`; the asterisk is shorthand that wraps the element in an `<ng-template>`.
- In modern templates, the built-in `@if`, `@for` and `@switch` blocks cover most structural needs.

## Q: How do I create a custom attribute directive?
Create a class with `@Directive` and an attribute selector, then use the `host` metadata to listen to events and bind properties on the element it is applied to.

```typescript
@Directive({
  selector: '[appHighlight]',
  host: {
    '(mouseenter)': 'on.set(true)',
    '(mouseleave)': 'on.set(false)',
    '[style.backgroundColor]': 'on() ? color() : null',
  },
})
export class HighlightDirective {
  color = input('yellow', { alias: 'appHighlight' });
  on = signal(false);
}
```

- Use it as `<p appHighlight="lightblue">Hover me</p>` after importing it into the component.
- `ng g directive highlight` generates the file.
- The `@HostListener` and `@HostBinding` decorators do the same job; the `host` object is the currently recommended style.

## Q: How do I write a custom structural directive?
Inject `TemplateRef` (the content to render) and `ViewContainerRef` (the place to render it), then create or clear the embedded view based on an input.

```typescript
@Directive({ selector: '[appUnless]' })
export class UnlessDirective {
  private tpl = inject(TemplateRef);
  private vcr = inject(ViewContainerRef);
  appUnless = input.required<boolean>();
  constructor() {
    effect(() => {
      this.vcr.clear();
      if (!this.appUnless()) this.vcr.createEmbeddedView(this.tpl);
    });
  }
}
```

- Use it as `<p *appUnless="isLoggedIn()">Please sign in.</p>`; the paragraph shows only when the condition is false.
- The asterisk turns the element into an `<ng-template>` and binds the expression to the input named like the selector.
- Creating and destroying views has a cost, so avoid toggling them for rapidly changing values.

## Q: What is content projection with ng-content?
Content projection lets a parent pass HTML into a child component, and `<ng-content>` marks the place in the child's template where that HTML appears.

```html
<!-- card component template -->
<div class="card">
  <header><ng-content select="[card-title]" /></header>
  <section><ng-content /></section>
</div>

<!-- usage in a parent -->
<app-card>
  <h3 card-title>Monthly sales</h3>
  <p>Up 12% from last month.</p>
</app-card>
```

- `select` sends matching elements to a named slot; everything else goes to the default `<ng-content>`.
- It suits reusable wrappers such as cards, dialogs and page layouts.
- Projected content belongs to the parent, so it uses the parent's data and the parent's component styles.

## Q: What is the difference between ng-template, ng-container and ng-content?
`ng-template` defines HTML that is not rendered until something uses it, `ng-container` groups elements without adding a DOM node, and `ng-content` shows HTML projected from a parent component.

- `<ng-template #emptyState>` is rendered later by `ngTemplateOutlet` or a structural directive.
- `<ng-container>` is a wrapper for a directive when an extra `<div>` would break your CSS layout or table markup.
- `<ng-content>` appears only inside a component template; projected content is created even if the slot sits in a false `@if`, so for truly conditional content, project an `ng-template` instead.

## Q: What are the main Angular lifecycle hooks and in what order do they run?
After the constructor, Angular calls `ngOnChanges`, `ngOnInit`, `ngDoCheck`, `ngAfterContentInit`, `ngAfterContentChecked`, `ngAfterViewInit`, `ngAfterViewChecked`, and finally `ngOnDestroy` when the component is removed.

- `ngOnChanges` runs before `ngOnInit` and again whenever a bound input changes; it is skipped when the component has no bound inputs.
- `ngOnInit` runs once after the first input values are set, which makes it a good place to start loading data.
- `ngDoCheck` and the two "Checked" hooks run on every change detection, so keep them very light.
- `ngAfterViewInit` is the first moment child views and view queries are ready.

## Q: What is the difference between the constructor and ngOnInit in a component?
The constructor runs when the class instance is created, before any inputs are set, while `ngOnInit` runs once after Angular has set the first input values.

- Use the constructor or field initializers for dependency injection with `inject()` and for creating effects.
- Use `ngOnInit` for start-up logic that needs input values, such as loading an order by an id input.
- Reading a required signal input in the constructor throws an error, because no value exists yet.

## Q: How do I access a child element or component after the view is ready?
Use the `viewChild()` signal query (or the older `@ViewChild` decorator) and read it in `ngAfterViewInit` or later, because the element does not exist before the view renders.

```typescript
export class ChartPanel implements AfterViewInit {
  canvas = viewChild.required<ElementRef<HTMLCanvasElement>>('canvas');

  ngAfterViewInit() {
    drawChart(this.canvas().nativeElement);
  }
}
```

```html
<canvas #canvas></canvas>
```

- `#canvas` is a template reference variable that the query looks up by name.
- `viewChild()` returns a signal, so you can also use it in `computed()` or `effect()`.
- Use `viewChildren()` to get all matching elements or components.

## Q: How do I run cleanup code when a component is destroyed?

Implement `ngOnDestroy`, or inject `DestroyRef` and register a callback with `onDestroy()`; both run when Angular removes the component.

- Example: start a timer in the constructor, then call `inject(DestroyRef).onDestroy(() => clearInterval(id))` right next to it.
- Clean up timers, manual event listeners, WebSocket connections and subscriptions not handled by the `async` pipe or `takeUntilDestroyed()`.
- `DestroyRef` keeps setup and cleanup side by side, and it also works in services and directives.
- Forgetting cleanup causes memory leaks and code that keeps running after the user leaves the page.

## Q: What causes ExpressionChangedAfterItHasBeenCheckedError and how do I fix it?
This development-mode error means a value bound in the template changed after Angular had already checked it in the same change detection pass, so the view would show inconsistent data.

- A common cause is setting a bound property in `ngAfterViewInit`, or a child component updating its parent's state while rendering.
- Fix it by setting the value earlier (constructor or `ngOnInit`), deriving it with `computed()`, or moving the change out of the render pass.
- Avoid hiding it with `setTimeout` unless you understand why the value changes late; the error usually points to a data-flow design problem.
- It never appears in production builds, because the extra verification pass runs only in development mode.

## Q: What is change detection in Angular, and what role does Zone.js play?
Change detection is the process where Angular checks component data and updates the DOM to match; Zone.js tells Angular when to run it by tracking asynchronous work.

- Zone.js patches browser APIs such as DOM events, timers and promises, so Angular knows when something may have changed.
- After such an event, Angular checks the component tree from the root, comparing bound values with their previous values.
- Signals tell Angular exactly which state changed, which is why newer apps can run without Zone.js.
- Heavy work inside template expressions slows down every check, so keep templates cheap.

## Q: What is the OnPush change detection strategy?

Setting `changeDetection: ChangeDetectionStrategy.OnPush` in the `@Component` decorator tells Angular to check that component only when it has a reason to, instead of on every application-wide run.

An OnPush component is checked when:
- an input receives a new reference,
- an event handler in its template runs,
- a signal read in its template changes, or the `async` pipe emits,
- `markForCheck()` is called manually.

It improves performance in large component trees and pushes you toward immutable data and signals.

## Q: Why does my OnPush child component not update when the parent changes a property of an object?
OnPush compares input references, so changing a property on the same object keeps the reference identical, and Angular skips checking the child.

```typescript
// Mutation: the OnPush child is not re-checked
this.user.name = 'Updated';

// New object: the child receives a new reference
this.user = { ...this.user, name: 'Updated' };
```

- Treat input data as immutable and replace objects and arrays instead of editing them in place.
- Better still, keep the data in a signal; when it changes, every OnPush component that reads it is marked for checking.
- Calling `ChangeDetectorRef.markForCheck()` also works, but it hides the real data-flow problem.

## Q: What is zoneless change detection in Angular?

Zoneless change detection runs Angular without Zone.js, so the view updates only when Angular is notified, mainly by signals, template events, the `async` pipe or `markForCheck()`.

- Enable it with `provideZonelessChangeDetection()` in the providers of `app.config.ts`, and remove `zone.js` from the polyfills in `angular.json`.
- Benefits: smaller bundles, fewer unnecessary checks and cleaner stack traces.
- Code that changes plain fields inside `setTimeout` or third-party callbacks will not refresh the view, so store that state in signals.
- Older versions named the provider with an "Experimental" prefix, so check the name for your version.

## Q: Why is calling a method like getTotal() in a template a performance problem?
A method call in a template runs again on every change detection cycle for that component, so expensive logic repeats many times even when the data has not changed.

```html
<!-- Runs again on every check -->
<p>Total: {{ getTotal() }}</p>
<!-- Reads a cached value -->
<p>Total: {{ total() }}</p>
```

```typescript
total = computed(() => this.items().reduce((s, i) => s + i.price, 0));
```

- A `computed()` signal recalculates only when `items` changes; reading it is cheap.
- A pure pipe is another good option for formatting logic.
- A trivial getter that returns a field is fine; the real problem is looping, sorting or filtering inside methods.

## Q: What is the difference between the inject() function and constructor injection?

Both ask Angular's injector for a dependency, but `inject()` is a function called in a field initializer or constructor, while constructor injection lists dependencies as constructor parameters.

- Compare `private api = inject(OrderService);` with `constructor(private api: OrderService) {}`.
- `inject()` is the modern default and is required in functional guards, resolvers and interceptors.
- It makes inheritance easier, because subclasses do not have to pass dependencies to `super()`.
- Both must run in an injection context, which is when Angular is creating the class.

## Q: What is an InjectionToken and when should I use one?

An `InjectionToken` is a unique key for injecting values that are not classes, such as configuration strings, settings objects or functions.

- Create one with `export const API_BASE_URL = new InjectionToken<string>('API_BASE_URL');`.
- Provide it with `{ provide: API_BASE_URL, useValue: '/api' }` and read it with `inject(API_BASE_URL)`.
- TypeScript interfaces disappear at runtime, so they cannot be used as DI keys; a token can, and its generic type keeps injection type-safe.
- A token can also carry a default value through its `providedIn: 'root'` and `factory` options.

## Q: What is the difference between useClass, useValue, useFactory and useExisting providers?
They are four ways to tell Angular what to return for a token: a new instance of a class, a fixed value, the result of a function, or an alias to another token.

```typescript
providers: [
  { provide: Logger, useClass: ConsoleLogger },
  { provide: APP_NAME, useValue: 'Shop' },
  { provide: STORAGE, useFactory: () => (isBrowser() ? localStorage : memoryStorage) },
  { provide: AuditLogger, useExisting: Logger },
]
```

- `useClass` is common for swapping implementations, such as a fake service in tests.
- `useFactory` can call `inject()` to use other dependencies while building the value.
- `useExisting` shares the same instance under two tokens instead of creating a second one.

## Q: How do hierarchical injectors work when I add a provider to a component?

Angular resolves a dependency by walking up from the requesting component's injector through its parents to the root, so a component-level provider gives that component and its children their own instance.

- Example: `providers: [OrderFormState]` in an order editor's `@Component` gives each editor a fresh instance, shared by its child components and destroyed with the editor.
- Root-provided services remain single instances for the whole app.
- Routes can also declare `providers`, creating an injector for a lazy-loaded feature.
- Providing a service in the wrong place is a common cause of "my data is not shared" bugs.

## Q: How do I fix the error that inject() must be called from an injection context?
Call `inject()` only in a field initializer, a constructor, a provider factory, or a functional guard, resolver or interceptor, not inside methods like `ngOnInit` or event handlers.

```typescript
// Wrong
ngOnInit() { const api = inject(ProductService); }

// Right
private api = inject(ProductService);
ngOnInit() { this.api.load(); }
```

- The same rule applies to `toSignal()`, `effect()` and `takeUntilDestroyed()` without arguments.
- If code must run later, capture an `Injector` and use `runInInjectionContext(injector, () => ...)`, or pass `{ injector }` to APIs that accept it.

## Q: How do I share data between two sibling components?

Put the shared state in a service that holds a signal, inject that service into both components, and let one component update it while the other reads it.

- The service keeps a private `signal<number | null>(null)`, exposes it through `asReadonly()`, and offers a `select(id)` method.
- The list component calls `select(id)`; the detail component reads `selected()` in its template and updates automatically.
- Siblings have no direct link, so passing data up and down through the parent with inputs and outputs works too, but gets clumsy in deep trees.
- A read-only signal makes every change go through the service's methods.

## Q: How can I manage simple app state with signals and no extra library?
Create a store service that holds private writable signals, exposes read-only signals and `computed()` values, and changes state only through named methods.

```typescript
@Injectable({ providedIn: 'root' })
export class CartStore {
  private items = signal<CartItem[]>([]);
  readonly all = this.items.asReadonly();
  readonly count = computed(() => this.items().length);
  readonly total = computed(() => this.items().reduce((s, i) => s + i.price, 0));

  add(item: CartItem) { this.items.update(list => [...list, item]); }
  clear() { this.items.set([]); }
}
```

- Components inject the store and read `count()` or `total()` directly in templates.
- Updates are immutable, so OnPush components refresh correctly.
- This pattern covers most small and medium apps.

## Q: When should I use NgRx instead of services with signals?
Consider NgRx when many features share complex state, a larger team needs strict and predictable patterns, or you want DevTools time-travel debugging and structured side-effect handling.

- Classic NgRx Store uses actions, reducers, selectors and effects: more code, but every change is explicit and traceable.
- NgRx SignalStore is a lighter, signal-based option for feature-level state.
- For forms, small apps or state used by a single screen, a signal service is simpler and easier to read.
- A practical rule: start simple, and adopt a library when the same state-sharing problems keep repeating across features.

## Q: How do I set up HttpClient in a standalone Angular application?

Add `provideHttpClient()` to the `providers` array in `app.config.ts`, then inject `HttpClient` wherever you need it.

- Optional features are passed as arguments, for example `provideHttpClient(withInterceptors([authInterceptor]), withFetch())`.
- `withInterceptors()` registers functional interceptors, which run in the listed order.
- `withFetch()` makes HttpClient use the browser Fetch API, which is recommended when you use server-side rendering.
- Importing `HttpClientModule` is the older NgModule approach and is deprecated in recent versions. Forgetting the provider causes a "No provider for HttpClient" error.

## Q: How do I get a typed response from HttpClient.get?

Pass the expected type as a generic argument, such as `this.http.get<Product[]>('/api/products')`, so the returned Observable and all code using it are typed.

- Define an interface, such as `Product` with `id`, `name` and `price`, that matches the API's JSON.
- The generic is only a compile-time promise: Angular does not validate the JSON at runtime.
- Keep interfaces in sync with your API's DTOs; OpenAPI client generators can create them from an ASP.NET Core Swagger document.
- Use `{ observe: 'response' }` when you also need headers or the status code.

## Q: How do I write a functional HTTP interceptor that adds a JWT token?
Write a function of type `HttpInterceptorFn`, clone the request with an `Authorization` header, pass it to `next`, and register it with `withInterceptors()`.

```typescript
export const authInterceptor: HttpInterceptorFn = (req, next) => {
  const token = inject(AuthService).token();
  if (!token) return next(req);

  return next(req.clone({
    setHeaders: { Authorization: `Bearer ${token}` },
  }));
};
```

- Requests are immutable, so you must use `clone()` to change them.
- `inject()` works inside interceptors because they run in an injection context.
- Attach tokens only to your own API's URLs, so tokens never leak to third-party hosts.

## Q: How do I handle HTTP errors in an Angular service?
Use the RxJS `catchError` operator on the request, inspect the `HttpErrorResponse`, then return a fallback value or rethrow a friendly error.

```typescript
getOrders() {
  return this.http.get<Order[]>('/api/orders').pipe(
    catchError((err: HttpErrorResponse) => {
      if (err.status === 404) return of([]);
      console.error('Orders failed', err.message);
      return throwError(() => new Error('Could not load orders.'));
    })
  );
}
```

- A status of 0 usually means a network failure or a CORS problem, not a server response.
- For app-wide handling, such as redirecting to login on 401, use an interceptor.
- Show users a clear message instead of raw error details.

## Q: Why does my HttpClient POST request never reach the server?

HttpClient Observables are cold, which means the request is sent only when something subscribes; calling `http.post()` without subscribing does nothing.

- `this.http.post('/api/orders', order);` on its own sends nothing.
- Add `.subscribe()`, use the `async` pipe, or convert with `toSignal()` or `await firstValueFrom(...)`.
- The opposite mistake also happens: subscribing twice sends two requests.
- Check the browser's Network tab first; if no request appears, a missing subscription is the usual cause.

## Q: What is the difference between switchMap, mergeMap, concatMap and exhaustMap?

All four map each value to an inner Observable, but they differ in what happens when a new value arrives while an earlier inner Observable is still running.

- `switchMap` cancels the previous one: best for search boxes and route parameter changes.
- `mergeMap` runs all of them in parallel: fine for independent requests, such as deleting several items.
- `concatMap` queues them and runs one at a time in order: good for saves that must not overlap.
- `exhaustMap` ignores new values until the current one finishes: ideal for a submit button that users click repeatedly.

## Q: How do I build a search box that calls the API as the user types?
Turn the input into an Observable, then use `debounceTime`, `distinctUntilChanged` and `switchMap`, so only the latest search is sent and older requests are cancelled.

```typescript
search = new FormControl('', { nonNullable: true });

results = toSignal(
  this.search.valueChanges.pipe(
    debounceTime(300),
    distinctUntilChanged(),
    switchMap(term => (term.length < 2 ? of([]) : this.api.search(term)))
  ),
  { initialValue: [] }
);
```

- `debounceTime(300)` waits until the user pauses typing.
- `distinctUntilChanged()` skips a term that equals the previous one.
- `switchMap` cancels outdated HTTP calls, so results never arrive out of order.

## Q: What is the difference between Subject, BehaviorSubject and ReplaySubject?

A `Subject` sends values only to current subscribers, a `BehaviorSubject` holds a current value and gives it to new subscribers immediately, and a `ReplaySubject` replays a chosen number of past values.

- `BehaviorSubject` needs an initial value, exposes the current one through its `value` property, and is the classic choice for state in RxJS-based services.
- `new ReplaySubject(3)` stores the last three values for late subscribers.
- A plain `Subject` suits one-off events, such as "item saved" notifications.
- In new code a signal is often simpler for state, while Subjects still suit event streams.

## Q: How do I unsubscribe automatically with takeUntilDestroyed?

Add `takeUntilDestroyed()` from `@angular/core/rxjs-interop` to the pipe, and the subscription completes when the component, directive or service is destroyed.

- Typical use in a constructor: `this.service.stream$.pipe(takeUntilDestroyed()).subscribe(...)`.
- Without arguments it must be called in an injection context, such as the constructor or a field initializer.
- Elsewhere, such as in `ngOnInit`, pass a `DestroyRef`: `takeUntilDestroyed(this.destroyRef)`.
- Put it last in the pipe, so it also stops work started by earlier operators.

## Q: What do toSignal() and toObservable() do?
`toSignal()` subscribes to an Observable and exposes its latest value as a signal, and `toObservable()` turns a signal into an Observable that emits when the signal changes.

```typescript
private api = inject(ProductService);
products = toSignal(this.api.getAll(), { initialValue: [] });

query = signal('');
results$ = toObservable(this.query).pipe(
  debounceTime(300),
  switchMap(q => this.api.search(q))
);
```

- `toSignal()` subscribes immediately and unsubscribes automatically when the component is destroyed.
- Without `initialValue`, the signal's type includes `undefined` until the first value arrives.
- Both functions need an injection context, so call them in field initializers or the constructor.

## Q: What is the difference between forkJoin and combineLatest?

`forkJoin` waits for all source Observables to complete and then emits their last values once, while `combineLatest` emits every time any source emits, after each has emitted at least once.

- `forkJoin` is ideal for parallel HTTP calls that each return a single value.
- Pass an object, as in `forkJoin({ customer: customer$, orders: orders$ })`, to get a result with named properties.
- If any source errors, `forkJoin` errors; if a source never completes, it never emits.
- `combineLatest` suits long-lived streams, such as combining filter values with a live data stream.

## Q: What is wrong with nesting subscribe() calls inside another subscribe()?
Nested subscriptions are hard to cancel, can leak memory, and lose control over ordering and errors; use a flattening operator such as `switchMap` instead.

```typescript
// Avoid
this.route.paramMap.subscribe(p => {
  this.api.getOrder(p.get('id')!).subscribe(o => (this.order = o));
});

// Better
order = toSignal(this.route.paramMap.pipe(
  switchMap(p => this.api.getOrder(p.get('id')!))
));
```

- With nesting, a fast route change can show an older order after a newer one.
- One pipeline means one subscription to clean up and one place to handle errors.

## Q: Why should a service expose an Observable instead of its Subject?

Exposing the raw `Subject` lets any component call `next()` and push values, so state can change from anywhere; returning `asObservable()` keeps all writes inside the service.

- Pattern: `private messages = new Subject<string>()` plus `readonly messages$ = this.messages.asObservable()`, with a `show(text)` method that calls `next()`.
- Consumers can only subscribe, so every change goes through one method that is easy to find and test.
- It is the same idea as exposing `asReadonly()` for signal-based state.
- By convention, Observable names end with a `$` suffix.

## Q: What is the difference between reactive forms and template-driven forms?
Reactive forms define the form model in the component class with `FormGroup` and `FormControl`, while template-driven forms build the model from directives such as `ngModel` in the template.

- Reactive forms (`ReactiveFormsModule`): explicit, strongly typed, easy to unit test, and good for complex or dynamic forms.
- Template-driven forms (`FormsModule`): less code for simple forms such as a login box, but the logic lives in the HTML.
- Reactive forms validate with validator functions; template-driven forms use attributes such as `required` and `minlength`.
- Choose one approach per form; most larger Angular apps standardize on reactive forms.

## Q: How do I build a reactive form with FormBuilder and show validation errors?
Inject `FormBuilder`, define controls with initial values and validators, bind the group with `[formGroup]`, and show a message when a control is invalid and touched.

```typescript
private fb = inject(FormBuilder);
form = this.fb.nonNullable.group({
  email: ['', [Validators.required, Validators.email]],
  password: ['', [Validators.required, Validators.minLength(8)]],
});
```

```html
<form [formGroup]="form" (ngSubmit)="login()">
  <input formControlName="email" />
  @if (form.controls.email.touched && form.controls.email.hasError('email')) {
    <small>Enter a valid email.</small>
  }
  <button [disabled]="form.invalid">Log in</button>
</form>
```

- Import `ReactiveFormsModule` into the component.
- Read all values with `this.form.getRawValue()`.

## Q: How do I write a custom validator for a reactive form?
Write a function that receives an `AbstractControl` and returns `null` when the value is valid or an error object when it is not, then add it to the control's validators.

```typescript
export function noWhitespaceOnly(): ValidatorFn {
  return (control: AbstractControl): ValidationErrors | null => {
    const value = (control.value ?? '') as string;
    return value.length > 0 && value.trim().length === 0
      ? { whitespace: true }
      : null;
  };
}

// usage in a form group
name: ['', [Validators.required, noWhitespaceOnly()]]
```

- The error key (`whitespace`) is what you check in the template with `hasError('whitespace')`.
- A factory function lets you pass parameters, such as a list of forbidden words.
- Keep validators synchronous and side-effect free; use async validators for server checks.

## Q: How do I validate that two password fields match?
Add a validator to the `FormGroup` rather than to one control, so it can read both values and return an error on the group when they differ.

```typescript
const passwordsMatch: ValidatorFn = group => {
  const pass = group.get('password')?.value;
  const confirm = group.get('confirm')?.value;
  return pass === confirm ? null : { mismatch: true };
};

form = this.fb.group(
  { password: ['', Validators.required], confirm: ['', Validators.required] },
  { validators: passwordsMatch }
);
```

- In the template, check `form.hasError('mismatch')` on the group, not on a control.
- A group validator reruns whenever any child control changes.
- Show the message near the confirm field, and only after the user has touched it.

## Q: What are typed reactive forms in Angular?

Typed reactive forms infer each control's type from its initial value, so `form.value` and `form.controls` are checked by TypeScript instead of being typed as `any`.

- A control created with `0` is a number control, so `setValue('ten')` is a compile error.
- By default a control's type includes `null`, because `reset()` sets it to null; controls built with `NonNullableFormBuilder` (or `fb.nonNullable`) reset to their initial value instead.
- `form.value` is a partial type because disabled controls are left out; `getRawValue()` includes every control.
- `UntypedFormGroup` and similar classes help when migrating older code.

## Q: What is a FormArray and when should I use it?
A `FormArray` holds a dynamic list of controls or groups, used when users can add or remove rows, such as phone numbers or invoice lines.

```typescript
form = this.fb.nonNullable.group({
  phones: this.fb.nonNullable.array([this.fb.nonNullable.control('')]),
});
get phones() { return this.form.controls.phones; }
addPhone() { this.phones.push(this.fb.nonNullable.control('')); }
removePhone(i: number) { this.phones.removeAt(i); }
```

```html
<div [formGroup]="form">
  <div formArrayName="phones">
    @for (ctrl of phones.controls; track ctrl) {
      <input [formControlName]="$index" />
    }
  </div>
</div>
```

- You can also validate the whole array, for example to require at least one item.

## Q: Why do I get an error that ngModel needs a name attribute inside a form?

Inside a `<form>`, each `ngModel` registers itself with the parent `NgForm` under its `name`, so Angular throws an error when the name is missing.

- Fix: `<input name="email" [(ngModel)]="user.email" required />` inside `<form #f="ngForm">`.
- The name becomes the key in `f.value`, for example `{ email: '...' }`.
- If the input should not be part of the form model, add `[ngModelOptions]="{ standalone: true }"` instead.
- Remember to import `FormsModule` into the component.

## Q: How do I register routes in a standalone Angular app?
Define a `Routes` array, pass it to `provideRouter()` in `app.config.ts`, and place `<router-outlet />` where routed components should render.

```typescript
export const routes: Routes = [
  { path: '', component: Home, title: 'Home' },
  { path: 'products', component: ProductList },
  { path: 'products/:id', component: ProductDetail },
];

export const appConfig: ApplicationConfig = {
  providers: [provideRouter(routes, withComponentInputBinding())],
};
```

- Import `RouterOutlet` and `RouterLink` into the components that use them.
- `title` sets the browser tab title for that route.
- Routes are matched in order, so put specific paths before any wildcard.

## Q: How do I lazy load a single component with loadComponent?
Use `loadComponent` with a dynamic `import()` in the route, and the build puts that component in a separate chunk that downloads only when the route is visited.

```typescript
export const routes: Routes = [
  {
    path: 'reports',
    loadComponent: () =>
      import('./reports/reports-page').then(m => m.ReportsPage),
  },
];
```

- If the file uses `export default`, you can shorten it to `loadComponent: () => import('./reports/reports-page')`.
- Do not import the component eagerly anywhere else, or it ends up in the main bundle anyway.
- Lazy loading reduces the initial download, which speeds up the first page load.

## Q: How do I lazy load a group of feature routes with loadChildren?

Point `loadChildren` at a file that exports a `Routes` array, so the whole feature's routes load together the first time the user enters it.

- In the main routes: `{ path: 'admin', loadChildren: () => import('./admin/admin.routes').then(m => m.ADMIN_ROUTES) }`.
- `admin.routes.ts` exports `ADMIN_ROUTES`, a normal `Routes` array with paths such as `''`, `'users'` and `'users/:id'`.
- Child paths are relative, so the URLs become `/admin`, `/admin/users` and `/admin/users/5`.
- Add `providers` to the parent route for services only that feature needs, and a `canMatch` guard to stop the chunk downloading for unauthorized users.

## Q: How do I read a route parameter like an id in a component?
Enable `withComponentInputBinding()` in `provideRouter` and declare an input named like the parameter, or read the parameter from `ActivatedRoute`.

```typescript
// route: { path: 'orders/:id', component: OrderDetail }
export class OrderDetail {
  private api = inject(OrderService);
  id = input.required<string>(); // filled from :id
  order = toSignal(toObservable(this.id).pipe(switchMap(id => this.api.get(id))));
}
```

- Route parameters always arrive as strings; convert them with `Number()` when needed.
- Without input binding, use `inject(ActivatedRoute).paramMap`, which emits again when the id changes while the same component stays on screen.
- Query parameters, such as `?page=2`, can be bound to inputs the same way.

## Q: How do I write a route guard as a function?
Export a function typed as `CanActivateFn` that uses `inject()` and returns `true`, `false` or a `UrlTree` for redirection, then add it to the route's `canActivate` array.

```typescript
export const authGuard: CanActivateFn = (route, state) => {
  const auth = inject(AuthService);
  if (auth.isLoggedIn()) return true;
  return inject(Router).createUrlTree(['/login'], {
    queryParams: { returnUrl: state.url },
  });
};

// { path: 'account', component: Account, canActivate: [authGuard] }
```

- Returning a `UrlTree` is cleaner than calling `router.navigate()` inside the guard.
- Other guard types include `CanMatchFn`, `CanDeactivateFn` and `CanActivateChildFn`.
- Guards only protect the UI; the ASP.NET Core API must still check authorization.

## Q: What is a route resolver and how do I write one?

A resolver loads data before the router activates a route, so the component starts with the data already available.

- Write a `ResolveFn<Product>` that calls `inject(ProductService)` and returns its Observable for the id in `route.paramMap`.
- Attach it as `resolve: { product: productResolver }`; the component reads it from route data, or as an input named `product` when `withComponentInputBinding()` is on.
- Navigation waits for the resolver, so a slow API makes the app feel frozen; consider loading inside the component with a spinner instead.
- Handle errors in the resolver, otherwise the navigation is cancelled.

## Q: How do I add a 404 page and redirects to my routes?
Use `redirectTo` for redirects, with `pathMatch: 'full'` on the empty path, and add a wildcard route `**` at the end to catch unknown URLs.

```typescript
export const routes: Routes = [
  { path: '', redirectTo: 'dashboard', pathMatch: 'full' },
  { path: 'dashboard', component: Dashboard },
  { path: 'old-reports', redirectTo: 'reports' },
  { path: 'reports', component: ReportsPage },
  { path: '**', component: NotFound },
];
```

- `pathMatch: 'full'` is required for the empty path; otherwise it would match every URL.
- The router uses the first route that matches, so the wildcard must be last.
- For the 404 page to work after a browser refresh, the web server must also return `index.html` for unknown paths.

## Q: How do I use environment files for different build settings?

Generate environment files with the CLI, export a settings object from each, and let the build swap the file through `fileReplacements` for each configuration.

- `ng generate environments` creates `environment.ts` (used for production) and `environment.development.ts`, and updates `angular.json`.
- Each file exports the same shape, for example `export const environment = { production: false, logLevel: 'debug' };`.
- Always import from `environments/environment`; during `ng serve` the build replaces it with the development file.
- Everything in these files ships to the browser, so never put secrets such as API keys or connection strings there.

## Q: How do I test a standalone component with TestBed?
Configure TestBed with the component in `imports`, create it with `createComponent`, set inputs, run change detection, and assert on the rendered DOM.

```typescript
describe('Greeting', () => {
  it('shows the name', async () => {
    await TestBed.configureTestingModule({ imports: [Greeting] }).compileComponents();
    const fixture = TestBed.createComponent(Greeting);
    fixture.componentRef.setInput('name', 'Sam');
    fixture.detectChanges();
    expect(fixture.nativeElement.textContent).toContain('Hello, Sam');
  });
});
```

- `setInput()` works for both signal inputs and `@Input` properties.
- `detectChanges()` renders the template; without it the bindings are not updated.
- Provide fake services through `providers` to keep the test isolated from real APIs.

## Q: How do I test a service that uses HttpClient without calling a real API?
Provide `provideHttpClient()` and `provideHttpClientTesting()`, then use `HttpTestingController` to expect a request and answer it with fake data through `flush()`.

```typescript
it('loads products', () => {
  TestBed.configureTestingModule({
    providers: [provideHttpClient(), provideHttpClientTesting()],
  });
  const service = TestBed.inject(ProductService);
  const http = TestBed.inject(HttpTestingController);
  service.getAll().subscribe(list => expect(list.length).toBe(1));
  http.expectOne('/api/products').flush([{ id: 1, name: 'Pen', price: 2 }]);
  http.verify();
});
```

- `provideHttpClient()` must come before `provideHttpClientTesting()`.
- `verify()` fails the test if unexpected requests were made.
- Test error paths with `flush(null, { status: 500, statusText: 'Server Error' })`.

## Q: What are practical ways to improve Angular app performance?
Most gains come from loading less code up front and doing less work during change detection.

- Lazy load routes with `loadComponent` or `loadChildren`, and use `@defer` for heavy parts of a page.
- Use `OnPush` and signals so only affected components are checked.
- Always `track` by a stable id in `@for` loops.
- Replace template method calls with `computed()` signals or pure pipes.
- Use `NgOptimizedImage` (the `ngSrc` attribute) for images, and watch the bundle size budgets in `angular.json`.
- Measure first with the Angular DevTools profiler and Lighthouse instead of guessing.

## Q: How does Angular protect an application against XSS attacks?
Angular treats every bound value as untrusted by default: interpolation escapes HTML, and values bound to `innerHTML`, URLs or styles are sanitized before they reach the DOM.

- XSS (cross-site scripting) means injecting script into a page so it runs in another user's browser.
- `{{ comment }}` containing a `<script>` tag shows it as text; it does not run.
- `[innerHTML]="comment"` keeps safe tags such as `<b>` but strips scripts and dangerous attributes, with a warning in the console.
- Writing to `ElementRef.nativeElement.innerHTML` directly, or building templates from strings, removes this protection; server-side validation and a Content Security Policy add further layers.

## Q: When is it safe to use DomSanitizer.bypassSecurityTrustHtml?

Only when the content is fully trusted, such as HTML your own team wrote or HTML already sanitized on the server; never with raw user input.

- Usage: `helpHtml = inject(DomSanitizer).bypassSecurityTrustHtml(trustedText)`, then bind it with `[innerHTML]="helpHtml"`.
- The bypass tells Angular to skip sanitization, so dangerous markup such as event handler attributes reaches the DOM unchanged.
- Similar methods exist for URLs, resource URLs (such as iframe sources) and styles.
- Keep every bypass in one small, reviewed place. For simple formatting, normal `[innerHTML]` sanitization is usually enough.

## Q: What is AOT compilation in Angular?
Ahead-of-Time (AOT) compilation converts templates and decorators into efficient JavaScript during the build, so the browser does not compile templates at runtime.

- It is the default for both `ng serve` and `ng build` in modern Angular.
- Template errors, such as a misspelled property or a wrong input type, are caught at build time instead of in production.
- The template compiler is not shipped to the browser, so bundles are smaller and the app starts faster.
- Strict template type checking (`strictTemplates` in `tsconfig.json`) makes these checks stronger and is enabled in new projects.

## Q: Why do I get a 404 error when I refresh a deep link in my deployed Angular app?

The web server looks for a real file at a path such as `/products/5`, but Angular routes exist only in the browser, so the server must return `index.html` for unknown paths.

- On IIS, add a URL Rewrite rule that sends non-file requests to `index.html`.
- On Nginx, use `try_files $uri $uri/ /index.html;`.
- When the app is served from ASP.NET Core's `wwwroot`, call `app.MapFallbackToFile("index.html")` after mapping your API endpoints.
- If the app lives in a sub-folder, build with `ng build --base-href /shop/` so asset paths resolve correctly.

## Q: My Angular app on port 4200 gets a CORS error calling my ASP.NET Core API. How do I fix it?
Add a CORS policy to the ASP.NET Core API that allows the Angular app's origin, and apply it with `UseCors` before authorization and endpoint mapping.

```csharp
var origins = builder.Configuration.GetSection("AllowedOrigins").Get<string[]>() ?? [];
builder.Services.AddCors(o => o.AddPolicy("AngularApp", p =>
    p.WithOrigins(origins).AllowAnyHeader().AllowAnyMethod()));

var app = builder.Build();
app.UseCors("AngularApp");
app.UseAuthorization();
app.MapControllers();
```

- List the Angular origin (scheme, localhost and port 4200) under `AllowedOrigins` in `appsettings.Development.json`.
- Origins must match exactly, with no trailing slash.
- CORS is enforced by the browser, which is why the same call works from Postman.
- `AllowCredentials()` cannot be combined with `AllowAnyOrigin()`.

## Q: How do I use the Angular dev server proxy to call a local ASP.NET Core API?
Create a proxy configuration file that forwards `/api` requests from the dev server to the API, so the browser sees a single origin and no CORS setup is needed during development.

```json
{
  "/api": {
    "target": "API_ADDRESS",
    "secure": false,
    "changeOrigin": true
  }
}
```

```bash
ng serve --proxy-config src/proxy.conf.json
```

- Replace `API_ADDRESS` with the API's full HTTPS address and port from its `launchSettings.json`.
- `secure: false` accepts the local development certificate.
- Call relative URLs such as `/api/products` from your services.
- You can set `proxyConfig` in the serve options of `angular.json` instead of passing the flag.
