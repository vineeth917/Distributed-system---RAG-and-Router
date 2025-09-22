function requireLogin(req, res, next) {
  if (req.session && req.session.user) return next();
  req.session.returnTo = req.originalUrl;
  return res.redirect('/login?msg=Please+log+in+to+continue');
}
module.exports = { requireLogin };
