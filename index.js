const express = require('express');
const router = express.Router();
const { requireLogin } = require('../middleware/auth');

// Demo-only user (replace with DB in real apps)
const USER = { username: 'student', password: 'ads123', displayName: 'ADS Student' };

// Home
router.get('/', (req, res) => {
  res.render('home', {
    user: req.session.user || null,
    msg: req.query.msg || null,
    title: 'Home | ADS-SJSU'
  });
});

// Login page
router.get('/login', (req, res) => {
  if (req.session.user) return res.redirect('/dashboard');
  res.render('login', {
    msg: req.query.msg || null,
    title: 'Login | ADS-SJSU'
  });
});

// Login action
router.post('/login', (req, res) => {
  const { username, password } = req.body;
  if (username === USER.username && password === USER.password) {
    req.session.user = { username: USER.username, name: USER.displayName };
    const redirectTo = req.session.returnTo || '/dashboard';
    delete req.session.returnTo;
    return res.redirect(redirectTo);
  }
  return res.redirect('/login?msg=Invalid+credentials');
});

// Protected dashboard
router.get('/dashboard', requireLogin, (req, res) => {
  res.render('dashboard', {
    user: req.session.user,
    msg: req.query.msg || null,
    title: 'Dashboard | ADS-SJSU'
  });
});

// Logout
router.get('/logout', (req, res) => {
  req.session.destroy(() => {
    res.clearCookie('sid');
    res.redirect('/?msg=You+have+been+logged+out');
  });
});

module.exports = router;
