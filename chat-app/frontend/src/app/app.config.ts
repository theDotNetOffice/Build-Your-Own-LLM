import { ApplicationConfig, provideBrowserGlobalErrorListeners } from '@angular/core';

// No router and no HttpClient: the app is one screen, and the API service uses fetch() directly
// because it needs to read the streamed answer piece by piece.
export const appConfig: ApplicationConfig = {
  providers: [provideBrowserGlobalErrorListeners()],
};
