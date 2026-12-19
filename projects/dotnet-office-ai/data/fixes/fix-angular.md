# Topic: Angular

## Q: How do I use the ngSwitchFor directive in an Angular template?
Angular has no `ngSwitchFor` directive; you loop with `@for` (or the older `*ngFor`) and choose between templates with `@switch` (or the older `[ngSwitch]`).

- `@for` needs a `track` expression, so Angular can reuse DOM elements when the list changes.
- `@switch` with `@case` shows one block for the matching value.
- The `@` control flow is built into the template syntax since Angular 17, with no import needed.

```html
@for (order of orders(); track order.id) {
  @switch (order.status) {
    @case ('paid') { <span>Paid</span> }
    @default { <span>Pending</span> }
  }
}
```

## Q: How do I get a service with the useService() function in Angular?
Angular has no `useService()` function; you get a service with the `inject()` function, or through a constructor parameter.

- Call `inject()` in a field initializer or a constructor, while Angular is creating the class.
- `inject()` also works in functional guards, resolvers and interceptors.
- Constructor injection is the older style, and both give you the same instance.

```typescript
export class OrdersComponent {
  private orders = inject(OrderService);
}
```

## Q: What does the ng optimize command do in the Angular CLI?
The Angular CLI has no `ng optimize` command; optimization is part of `ng build`, which builds for production by default.

- A production build minifies the code, removes unused code and adds hashes to file names.
- Budgets in `angular.json` warn you, or fail the build, when bundles grow too big.
- Lazy loading routes keeps the first download small.

## Q: Why does Angular re-render the whole page on every click?
It does not: Angular updates only the parts of the DOM whose bound values changed, and the rest of the page stays as it is.

- After an event, change detection checks the bindings, and only changed values are written to the DOM.
- With signals, Angular knows exactly which views read a changed signal.
- `OnPush` components are checked only when their inputs, events or signals change.

If an app feels slow, look for expensive work inside templates or functions called from bindings.

## Q: Why must Angular apps be written in plain JavaScript instead of TypeScript?
They are not: Angular is written in TypeScript, and new Angular projects use TypeScript by default.

- TypeScript adds types, so many mistakes show up in the editor before the app runs.
- The Angular CLI compiles the TypeScript and the templates to JavaScript for the browser.
- Decorators, typed forms and typed HTTP responses all build on TypeScript.

You still need to understand JavaScript, because TypeScript is JavaScript with types on top.
