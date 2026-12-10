# DragSelect 3.2.2

`ds.esm.min.js` is `dist/ds.esm.min.js` from the npm package
[dragselect@3.2.2](https://www.npmjs.com/package/dragselect/v/3.2.2), unchanged. The
app's chip lists use it to select chips by dragging a rectangle. It is shipped with
climepi, rather than loaded from a CDN, so that the app runs no code from elsewhere.

- Source: <https://github.com/ThibaultJanBeyer/DragSelect/tree/v3.2.2>
- License: GNU GPL v3, under DragSelect's open source license option (see `LICENSE`),
  which is compatible with climepi's GPL-3.0 license.
- SHA-384 of `ds.esm.min.js`:
  `ab7b8afd8d1140370a007120742e19d63be6d63f7d64933311cdb2c4ea121db09ebc230f0d217bdd4544ec058e9878ac`

To update it, download the package from the npm registry, check its `integrity` value
against the registry's metadata, copy `dist/ds.esm.min.js` and `LICENSE` here, and
update the version and checksum in this file and in `climepi/app/_components.py`.
