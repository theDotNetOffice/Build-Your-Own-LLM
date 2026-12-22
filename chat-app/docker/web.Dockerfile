# Ep 16: the Angular chat app (Ep 15), built once and served by nginx. Build context: the repo root.
# Stage 1 builds the app with Node; stage 2 keeps only the built files, so the final image has no Node in it.
FROM node:22-slim AS build
WORKDIR /web
COPY chat-app/frontend/package.json chat-app/frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY chat-app/frontend/ ./
RUN npm run build

FROM nginx:1.29-alpine
# nginx fills ${WEB_API_KEY} and ${API_UPSTREAM} into this file when the container starts
COPY chat-app/docker/nginx.conf.template /etc/nginx/templates/default.conf.template
COPY --from=build /web/dist/dotnet-office-chat/browser /usr/share/nginx/html
EXPOSE 80
