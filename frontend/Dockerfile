FROM nginx:alpine

#copy the html file into the nginx web root
COPY index.html /usr/share/nginx/html/index.html

#replace the default nginx config with ours
COPY nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 80
