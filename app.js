require('dotenv').config();
const path = require('path');
const express = require('express');
const session = require('express-session');
const expressLayouts = require('express-ejs-layouts');

const routes = require('./routes');

const app = express();

// ----- Views (EJS + layouts) -----
app.set('view engine', 'ejs');
app.set('views', path.join(__dirname, 'views'));
app.use(expressLayouts);
app.set('layout', 'layout'); // views/layout.ejs as the default wrapper

// Static assets
app.use(express.static(path.join(__dirname, 'public')));

// Parse form bodies for login POST
app.use(express.urlencoded({ extended: true }));

// ----- Session -----
const ONE_HOUR = 1000 * 60 * 60;
const isProd = process.env.NODE_ENV === 'production';
if (isProd) app.set('trust proxy', 1); // secure cookies behind proxies

app.use(
  session({
    name: 'sid',
    secret: process.env.SESSION_SECRET || 'dev_secret_change_me',
    resave: false,
    saveUninitialized: false,
    cookie: {
      httpOnly: true,
      sameSite: 'lax',
      secure: isProd,   // true in production over HTTPS
      maxAge: ONE_HOUR
    }
    // MemoryStore is fine for a demo. Use a real store for production.
  })
);

// ----- Routes -----
app.use('/', routes);

// ----- 404 & errors -----
app.use((req, res) => res.status(404).send('404 Not Found'));
app.use((err, req, res, next) => {
  console.error(err);
  res.status(500).send('Server Error');
});

// ----- Start -----
const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log(`ADS-SJSU auth app listening on http://localhost:${PORT}`);
});
